package server

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/raketenkater/ggrun/pkg/libhub"
)

// Process wraps a running llama-server subprocess.
type Process struct {
	Cmd  *exec.Cmd
	Port int
	// host is where readiness is polled: the backend's --host, or localhost
	// for a wildcard bind.
	host   string
	cancel context.CancelFunc
	// startCanceled is StartOptions.Cancel; nil never fires.
	startCanceled <-chan struct{}
	LogBuf        *threadSafeBuffer // captured stderr for post-launch probe

	// done closes exactly once after cmd.Wait records its result. Keeping the
	// result separately avoids the old receive-and-reinsert channel pattern,
	// which made concurrent readiness checks and Stop calls unnecessarily
	// interdependent.
	done               chan struct{}
	waitMu             sync.RWMutex
	waitErr            error
	scopeUnit          string
	scopeMode          scopeMode
	statsMu            sync.Mutex
	memoryPeakBytes    uint64
	memoryOOMKillCount uint64
	memoryPeakValid    bool
	memoryOOMKillValid bool
	// memoryHighMB/memoryMaxMB are the scope's current limits as ggrun set
	// them: at launch and by every successful SetMemory*MB. Guarded by statsMu.
	memoryHighMB int
	memoryMaxMB  int
	// releaseLifetime drops the platform tie that ends the backend with ggrun
	// (the Windows job object; nil elsewhere). Releasing it kills what is left.
	releaseLifetime func()

	stopOnce sync.Once
	stopDone chan struct{}
	stopErr  error
}

// MemoryPeakBytes returns the kernel-recorded peak for the backend's transient
// cgroup. Call it before Stop removes the scope.
func (p *Process) MemoryPeakBytes() (uint64, error) {
	if p == nil || p.scopeUnit == "" {
		return 0, fmt.Errorf("backend has no memory scope")
	}
	p.captureMemoryStats()
	p.statsMu.Lock()
	defer p.statsMu.Unlock()
	if !p.memoryPeakValid {
		return 0, fmt.Errorf("backend memory scope statistics are unavailable")
	}
	return p.memoryPeakBytes, nil
}

func (p *Process) MemoryOOMKillCount() (uint64, error) {
	if p == nil || p.scopeUnit == "" {
		return 0, fmt.Errorf("backend has no memory scope")
	}
	p.captureMemoryStats()
	p.statsMu.Lock()
	defer p.statsMu.Unlock()
	if !p.memoryOOMKillValid {
		return 0, fmt.Errorf("backend memory scope statistics are unavailable")
	}
	return p.memoryOOMKillCount, nil
}

// MemoryLimitsMB returns the backend scope's current memory.high and
// memory.max in MiB as ggrun last set them; zero means no scope or unset.
func (p *Process) MemoryLimitsMB() (highMB, maxMB int) {
	if p == nil || p.scopeUnit == "" {
		return 0, 0
	}
	p.statsMu.Lock()
	defer p.statsMu.Unlock()
	return p.memoryHighMB, p.memoryMaxMB
}

func (p *Process) recordMemoryLimits(highMB, maxMB int) {
	p.statsMu.Lock()
	defer p.statsMu.Unlock()
	if highMB > 0 {
		p.memoryHighMB = highMB
	}
	if maxMB > 0 {
		p.memoryMaxMB = maxMB
	}
}

func (p *Process) captureMemoryStats() {
	if p.scopeUnit == "" {
		return
	}
	peak, oomKills, peakErr, oomErr := scopeMemoryStats(p.scopeUnit, p.scopeMode)
	p.statsMu.Lock()
	defer p.statsMu.Unlock()
	if peakErr == nil {
		if peak > p.memoryPeakBytes {
			p.memoryPeakBytes = peak
		}
		p.memoryPeakValid = true
	}
	if oomErr == nil {
		if oomKills > p.memoryOOMKillCount {
			p.memoryOOMKillCount = oomKills
		}
		p.memoryOOMKillValid = true
	}
}

func (p *Process) monitorMemoryStats() {
	ticker := time.NewTicker(250 * time.Millisecond)
	defer ticker.Stop()
	for {
		p.captureMemoryStats()
		select {
		case <-p.done:
			p.captureMemoryStats()
			return
		case <-ticker.C:
		}
	}
}

// StartOptions controls process-launch behavior outside the backend argv.
type StartOptions struct {
	EnvOverrides []string
	// MemoryHighMB is the cgroup reclaim/throttle boundary. It must never exceed
	// MemoryMaxMB. A zero value leaves the soft boundary unset.
	MemoryHighMB int
	// MemoryMaxMB, when positive, asks the platform launcher to put the backend
	// in a hard host-memory scope. This is intentionally not a llama-server flag:
	// if the backend or CUDA runtime overruns the plan, only that scope is killed.
	MemoryMaxMB int
	// NoProgressWindow, when positive, ends a start that has not become ready
	// only after none of its load signals grew for this long: page cache of
	// the model shards (cachestat), the family's read_bytes and RssFile, the
	// backend scope's pgfault/pgsteal, and backend output. The timeout
	// argument is then a hard total limit, or none when it is not positive.
	// Off Linux, where those counters do not exist, the window is applied as
	// a hard total limit instead.
	NoProgressWindow time.Duration
	// LazyRanges are byte ranges of the model shards that the backend maps
	// lazily and does not read during load (sparse lookup tables under a
	// lazy policy). They are left out of the expected bytes and of the page
	// cache that load progress counts.
	LazyRanges []ShardRange
	// ProgressOut receives ggrun's own start and progress lines when the
	// backend's output is discarded (a contained probe); ProgressTag prefixes
	// them, "[launch]" by default. Backend output itself is not forwarded.
	ProgressOut io.Writer
	ProgressTag string
	// Cancel, when closed, ends a start that is not ready yet: the backend is
	// stopped and the start fails with ErrStartCanceled.
	Cancel <-chan struct{}
	// Background keeps the start's own status lines off the terminal, because
	// another program (Claude Code) draws on it; they go to termErr only.
	Background bool
}

// StartRefused is a start that PreStartCheck or StartGuard did not allow. Trying
// again would run a backend the launch's own safety check rejects.
type StartRefused struct{ Err error }

func (e *StartRefused) Error() string { return e.Err.Error() }
func (e *StartRefused) Unwrap() error { return e.Err }

// ErrStartCanceled is a start ended by StartOptions.Cancel.
var ErrStartCanceled = errors.New("start canceled")

// Backend log retention. A verbose backend writes hundreds of megabytes over a
// long session; keeping all of it in memory grows ggrun without bound. The
// head holds the load phase, which the buffer, KV and offload parsers read;
// the tail holds recent output for the watchdog and failure reports.
const (
	logHeadCap = 16 << 20
	logTailCap = 16 << 20
)

// threadSafeBuffer is the backend's captured output: the first headCap bytes
// and the most recent tailCap bytes, behind a mutex. Offsets are absolute byte
// counts of everything written, so Since stays monotonic after dropping.
type threadSafeBuffer struct {
	mu        sync.Mutex
	head      []byte
	tail      []byte
	written   int
	lastWrite time.Time
	// headCap and tailCap override the defaults in tests.
	headCap, tailCap int
}

func (b *threadSafeBuffer) caps() (int, int) {
	h, t := b.headCap, b.tailCap
	if h <= 0 {
		h = logHeadCap
	}
	if t <= 0 {
		t = logTailCap
	}
	return h, t
}

func (b *threadSafeBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if len(p) > 0 {
		b.lastWrite = time.Now()
	}
	headCap, tailCap := b.caps()
	b.written += len(p)
	rest := p
	if room := headCap - len(b.head); room > 0 && len(b.tail) == 0 {
		n := min(room, len(rest))
		b.head = append(b.head, rest[:n]...)
		rest = rest[n:]
	}
	if len(rest) > 0 {
		b.tail = append(b.tail, rest...)
		// Compact only after a quarter of slack, so trimming is amortised.
		if len(b.tail) > tailCap+tailCap/4 {
			b.tail = append([]byte(nil), b.tail[len(b.tail)-tailCap:]...)
		}
	}
	return len(p), nil
}

// dropped is how many bytes between head and tail are no longer kept.
func (b *threadSafeBuffer) dropped() int {
	return b.written - len(b.head) - len(b.tail)
}

func (b *threadSafeBuffer) gapMarker() string {
	return fmt.Sprintf("\n[ggrun: %d bytes of backend output not kept]\n", b.dropped())
}

// Written is the number of bytes the backend has written so far.
func (b *threadSafeBuffer) Written() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.written
}

// LastWrite is when the backend last produced output; zero when it never did.
func (b *threadSafeBuffer) LastWrite() time.Time {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.lastWrite
}

// StartupFailure is the supervisor's typed account of a backend that never
// became ready. A log that stops after a few seconds says nothing about the
// remaining wait; this records how the wait actually ended and how long the
// backend had been silent, so a stalled load is distinguishable from a slow one.
type StartupFailure struct {
	// Outcome is "timeout" (readiness deadline expired and the process was
	// stopped), "exited" (the process ended on its own) or "health-error" (the
	// health endpoint reported a failure).
	Outcome string
	Elapsed time.Duration
	// Timeout is the hard total limit, zero when the start had none.
	Timeout time.Duration
	// NoProgressWindow is the no-progress window, zero when not used.
	NoProgressWindow time.Duration
	// LastOutputAge is the time between the backend's last output and the end
	// of the wait; -1 when it produced no output at all.
	LastOutputAge time.Duration
	Err           error
}

func (e *StartupFailure) Error() string {
	if e == nil || e.Err == nil {
		return "backend startup failed"
	}
	return e.Err.Error()
}

func (e *StartupFailure) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Err
}

func (b *threadSafeBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.dropped() == 0 {
		return string(b.head) + string(b.tail)
	}
	return string(b.head) + b.gapMarker() + string(b.tail)
}

// Since returns the output written after offset and the new end offset, so a
// watcher that runs for the whole serving session reads each byte once instead
// of copying a log that reaches hundreds of megabytes at verbose levels.
// Offsets count every byte written; output that is no longer kept is replaced
// by one marker line.
func (b *threadSafeBuffer) Since(offset int) (string, int) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if offset < 0 || offset > b.written {
		offset = 0
	}
	tailStart := b.written - len(b.tail)
	switch {
	case offset >= tailStart:
		return string(b.tail[offset-tailStart:]), b.written
	case offset < len(b.head):
		if b.dropped() == 0 {
			return string(b.head[offset:]) + string(b.tail), b.written
		}
		return string(b.head[offset:]) + b.gapMarker() + string(b.tail), b.written
	default:
		return b.gapMarker() + string(b.tail), b.written
	}
}

func (b *threadSafeBuffer) Tail(max int) string {
	b.mu.Lock()
	defer b.mu.Unlock()
	if len(b.tail) >= max {
		return string(b.tail[len(b.tail)-max:])
	}
	data := append(append([]byte(nil), b.head...), b.tail...)
	if len(data) > max {
		data = data[len(data)-max:]
	}
	return string(data)
}

// StartWithTimeout launches llama-server with a custom readiness timeout. The
// backend's ongoing logs stream to the process's own stdout/stderr.
func StartWithTimeout(args []string, port int, timeout time.Duration) (*Process, error) {
	return StartWithTimeoutTo(args, port, timeout, os.Stdout, os.Stderr)
}

// StartWithTimeoutTo is StartWithTimeout but streams the backend's ongoing logs
// to termOut/termErr instead of os.Stdout/os.Stderr. claude-code mode passes a
// log file here so the backend's per-request log spam doesn't bleed into Claude
// Code's terminal UI once ggrun hands the terminal to the `claude` client.
func StartWithTimeoutTo(args []string, port int, timeout time.Duration, termOut, termErr io.Writer) (*Process, error) {
	return StartWithTimeoutToOptions(args, port, timeout, termOut, termErr, StartOptions{})
}

// StartWithTimeoutToEnv is StartWithTimeoutTo with explicit child-environment
// overrides. It is used for truly isolating a helper model to one physical GPU:
// llama.cpp's --device controls tensor placement but still initializes CUDA
// contexts on every visible device.
func StartWithTimeoutToEnv(args []string, port int, timeout time.Duration, termOut, termErr io.Writer, envOverrides []string) (*Process, error) {
	return StartWithTimeoutToOptions(args, port, timeout, termOut, termErr, StartOptions{EnvOverrides: envOverrides})
}

// StartWithTimeoutToOptions is StartWithTimeoutTo with explicit launch options.
func StartWithTimeoutToOptions(args []string, port int, timeout time.Duration, termOut, termErr io.Writer, opts StartOptions) (*Process, error) {
	blockIfStopping()
	args = LoadModeArgs(args)
	ctx, cancel := context.WithCancel(context.Background())
	scopeUnit := ""
	launchArgs := args
	outerEnvOverrides := opts.EnvOverrides
	if opts.MemoryMaxMB > 0 {
		scopeUnit = nextScopeUnitName()
		// systemd's transient service does not have to inherit the invoking
		// client's environment. Put launch-only overrides inside the scope so
		// CUDA visibility, LD_PRELOAD guards, and backend library paths apply to
		// the backend rather than to systemd-run itself.
		launchArgs = commandWithEnvironment(args, opts.EnvOverrides)
		outerEnvOverrides = nil
	}
	cmdArgs, owner, err := scopedCommandArgsWithLimits(launchArgs, opts.MemoryHighMB, opts.MemoryMaxMB, scopeUnit)
	if err != nil {
		cancel()
		return nil, err
	}
	if owner == scopeNone {
		// Explicit uncontained opt-out: no unit exists to observe, resize or stop.
		scopeUnit = ""
		cmdArgs = args
		outerEnvOverrides = opts.EnvOverrides
	}
	cmd := exec.CommandContext(ctx, cmdArgs[0], cmdArgs[1:]...)
	setSysProcAttr(cmd)
	// Capture stdout/stderr to a buffer for the post-launch probe. On a TTY we
	// keep the screen clean during model load only when writing directly to the
	// terminal; a caller-provided log file should receive startup output too.
	logBuf := &threadSafeBuffer{}
	tty := stdoutIsTTY() && !opts.Background
	streamFromStart := streamLogsFromStart(tty, termOut, termErr)
	logStartupEvents := dedicatedLogWriter(termOut, termErr)
	// os/exec may copy stdout and stderr concurrently while the readiness loop
	// emits health-check events. Callers are allowed to pass the same writer for
	// both streams (for example, a bytes.Buffer or one log file), so serialize
	// every terminal/log write through one shared lock.
	termMu := &sync.Mutex{}
	safeTermOut := &lockedWriter{mu: termMu, dst: termOut}
	safeTermErr := &lockedWriter{mu: termMu, dst: termErr}
	live := &atomic.Bool{}
	live.Store(streamFromStart)
	cmd.Stdout = &gatedWriter{buf: logBuf, term: safeTermOut, live: live}
	cmd.Stderr = &gatedWriter{buf: logBuf, term: safeTermErr, live: live}

	cmd.Env = OverrideEnv(ChildEnv(os.Environ(), args), outerEnvOverrides)

	limit := newStartLimit(timeout, opts.NoProgressWindow)
	// Open the shards before the backend starts: the cachestat baseline is the
	// page cache this load found, not what it has already read.
	progress := newLoadProgressTrackerWith(0, args, defaultLoadSignalReaders(), scopeUnit, logBuf, opts.LazyRanges...)
	defer progress.Close()
	tag := opts.ProgressTag
	if tag == "" {
		tag = "[launch]"
	}
	eventsOn, eventsW := logStartupEvents, io.Writer(safeTermErr)
	if opts.ProgressOut != nil {
		if tty && sameFileWriter(opts.ProgressOut, os.Stderr) {
			eventsOn = false // the terminal spinner already shows it
		} else {
			eventsOn, eventsW = true, &lockedWriter{mu: termMu, dst: opts.ProgressOut}
		}
	}

	select {
	case <-opts.Cancel:
		cancel()
		return nil, ErrStartCanceled
	default:
	}
	if PreStartCheck != nil {
		if err := PreStartCheck(); err != nil {
			cancel()
			return nil, fmt.Errorf("start server: %w", &StartRefused{err})
		}
	}
	// A shutdown signal from here until the caller's own loop owns it stops
	// this backend instead of killing ggrun around it.
	installSignalGuard()
	if err := cmd.Start(); err != nil {
		cancel()
		return nil, fmt.Errorf("start server: %w", err)
	}

	p := &Process{Cmd: cmd, Port: port, host: readinessHost(args), cancel: cancel, startCanceled: opts.Cancel, LogBuf: logBuf, done: make(chan struct{}), stopDone: make(chan struct{}), scopeUnit: scopeUnit, scopeMode: owner}
	// Without this tie an abrupt ggrun exit on Windows (Ctrl+C during model
	// load) left llama-server running and holding its VRAM.
	if release, err := bindToParentLifetime(cmd); err != nil {
		fmt.Fprintf(os.Stderr, "[launch] warning: backend will not stop if ggrun exits abruptly: %v\n", err)
	} else {
		p.releaseLifetime = release
	}
	trackLive(p)
	if scopeUnit != "" {
		// The scope argv clamps MemoryHigh to MemoryMax; record the same values.
		p.recordMemoryLimits(min(opts.MemoryHighMB, opts.MemoryMaxMB), opts.MemoryMaxMB)
		go p.monitorMemoryStats()
	}
	go func() {
		err := cmd.Wait()
		p.waitMu.Lock()
		p.waitErr = err
		p.waitMu.Unlock()
		close(p.done)
	}()

	if scopeUnit != "" {
		// Fail closed: a launch admitted under a memory limit must not run
		// without it.
		if err := verifyScopeMemoryLimit(scopeUnit, owner, opts.MemoryMaxMB); err != nil {
			_ = p.Stop()
			return nil, fmt.Errorf("start server: %w."+scopeOptOutHintText(), err)
		}
	}
	if StartGuard != nil {
		// Fail closed: a backend its guard does not watch must not run. Stop
		// ends the whole scope, so a server behind the wrapper ends too.
		if err := StartGuard(p); err != nil {
			_ = p.Stop()
			return nil, fmt.Errorf("start server: %w", &StartRefused{err})
		}
	}
	start := time.Now()
	logStartupEvent(eventsOn, eventsW, "%s health check: polling http://%s:%d/health then /v1/models (%s)", tag, readinessHost(args), port, limit)
	logStartupEvent(eventsOn, eventsW, "%s", loadingIntroLimit(args, limit, tag))
	progress.pid = cmd.Process.Pid
	watch := newStartWatch(limit, start)
	stopSpin := make(chan struct{})
	spinDone := make(chan struct{})
	go func() {
		defer close(spinDone)
		spinUntilReady(stopSpin, logBuf, start, watch, progress, tty, eventsW, eventsOn, tag)
	}()
	err = p.waitReadyWatch(watch)
	close(stopSpin)
	<-spinDone
	if tty {
		fmt.Fprint(os.Stderr, "\r\033[K") // clear the spinner line
	}
	if err != nil {
		failure := &StartupFailure{Outcome: startupOutcome(p, err), Elapsed: time.Since(start), Timeout: limit.total,
			NoProgressWindow: limit.window, LastOutputAge: -1, Err: err}
		if last := logBuf.LastWrite(); !last.IsZero() {
			failure.LastOutputAge = time.Since(last)
		}
		logStartupEvent(eventsOn, eventsW, "%s health check failed after %s: %v", tag, time.Since(start).Round(time.Second), err)
		if tty && !errors.Is(err, ErrStartCanceled) {
			fmt.Fprintln(os.Stderr, "[launch] backend failed to start; last output:")
			fmt.Fprintln(os.Stderr, tailLines(logBuf.String(), 20))
		}
		p.Stop()
		blockIfStopping()
		return p, fmt.Errorf("server not ready: %w", failure)
	}
	live.Store(true) // backend is up — stream its logs from here on
	logStartupEvent(eventsOn, eventsW, "%s health check OK after %s", tag, time.Since(start).Round(time.Second))
	if tty {
		fmt.Fprintf(os.Stderr, "[launch] model loaded - server ready in %s\n", time.Since(start).Round(time.Second))
	}
	return p, nil
}

// PreStartCheck and StartGuard are nil unless the launch sets them (the
// temperature stop of AMD cards, cmd/ggrun). PreStartCheck runs
// before every backend start and refuses it with an error; StartGuard runs
// once the process exists and must arm its watcher or fail, which stops the
// backend.
var (
	PreStartCheck func() error
	StartGuard    func(p *Process) error
)

// startupOutcome classifies why readiness failed. A process that already ended
// exited on its own; otherwise the supervisor gave up on a live process.
func startupOutcome(p *Process, err error) string {
	select {
	case <-p.done:
		return "exited"
	default:
	}
	if strings.HasPrefix(err.Error(), "timeout waiting for server") {
		return "timeout"
	}
	return "health-error"
}

func commandWithEnvironment(args, overrides []string) []string {
	if len(args) == 0 || len(overrides) == 0 {
		return args
	}
	out := make([]string, 0, 1+len(overrides)+len(args))
	out = append(out, "/usr/bin/env")
	out = append(out, overrides...)
	return append(out, args...)
}

// OverrideEnv applies KEY=value entries with last-writer-wins semantics while
// removing inherited duplicates. os/exec accepts duplicate keys, but libc and
// platform behavior differ over which occurrence getenv returns.
func OverrideEnv(env, overrides []string) []string {
	if len(overrides) == 0 {
		return env
	}
	keys := map[string]bool{}
	for _, item := range overrides {
		if key, _, ok := strings.Cut(item, "="); ok && key != "" {
			keys[key] = true
		}
	}
	out := make([]string, 0, len(env)+len(overrides))
	for _, item := range env {
		key, _, ok := strings.Cut(item, "=")
		if ok && keys[key] {
			continue
		}
		out = append(out, item)
	}
	return append(out, overrides...)
}

// HIPLaunch says that this process starts its backend on AMD cards with a HIP
// (ROCm) build, which the CUDA variables mean nothing to. It is set together
// with the cards' ROCR_VISIBLE_DEVICES.
var HIPLaunch bool

// ChildEnv applies the process environment shared by initial and recovery
// launches. PCI ordering keeps detected indices aligned with CUDA. For an
// explicit multi-GPU split, llama.cpp documents larger CUDA launch queues as a
// pipeline optimization; the measured parallel-4 MoE aggregate improved 2.3%.
// A user-provided value always wins. A HIP launch (HIPLaunch) gets neither.
func ChildEnv(env, args []string) []string { return ChildEnvFor(env, args, HIPLaunch) }

// ChildEnvFor is ChildEnv for a plan, whose cards this process does not have in
// its environment: hip says that its backend is a HIP build.
func ChildEnvFor(env, args []string, hip bool) []string {
	filtered := make([]string, 0, len(env)+2)
	hasQueueOverride := false
	for _, e := range env {
		if strings.HasPrefix(e, "CUDA_DEVICE_ORDER=") {
			continue
		}
		if strings.HasPrefix(e, "CUDA_SCALE_LAUNCH_QUEUES=") {
			if hip {
				continue
			}
			hasQueueOverride = true
		}
		filtered = append(filtered, e)
	}
	if hip {
		return libhub.ApplyToChildEnv(filtered)
	}
	filtered = append(filtered, "CUDA_DEVICE_ORDER=PCI_BUS_ID")
	if !hasQueueOverride && hasMultiGPUSplit(args) {
		filtered = append(filtered, "CUDA_SCALE_LAUNCH_QUEUES=4x")
	}
	return libhub.ApplyToChildEnv(filtered)
}

func hasMultiGPUSplit(args []string) bool {
	for i := 0; i+1 < len(args); i++ {
		if (args[i] == "--tensor-split" || args[i] == "-ts") && strings.Contains(args[i+1], ",") {
			return true
		}
	}
	return false
}

// readinessHost is the address to poll for a backend started with args.
// Polling localhost regardless of --host meant a server bound to one specific
// address (a LAN IP, or another loopback such as 127.0.0.2) loaded fully and
// was still reported as never ready.
func readinessHost(args []string) string {
	host := ""
	for i, arg := range args {
		if arg == "--host" && i+1 < len(args) {
			host = args[i+1]
		} else if value, ok := strings.CutPrefix(arg, "--host="); ok {
			host = value
		}
	}
	return ClientHost(host)
}

// ClientHost is the address a local client should use to reach a server bound
// to host: localhost for a wildcard or unset bind, otherwise the bound address
// itself (bracketed for IPv6).
func ClientHost(host string) string {
	host = strings.Trim(strings.TrimSpace(host), "[]")
	switch host {
	case "", "0.0.0.0", "::":
		return "localhost"
	}
	if strings.Contains(host, ":") {
		return "[" + host + "]"
	}
	return host
}

// startLimit is how a start that never becomes ready ends.
type startLimit struct {
	total  time.Duration // hard total limit; zero: none
	window time.Duration // no-progress window; zero: none
}

func newStartLimit(timeout, window time.Duration) startLimit {
	if window <= 0 {
		return startLimit{total: timeout}
	}
	if !loadSignalsSupported {
		if timeout <= 0 || window < timeout {
			timeout = window
		}
		return startLimit{total: timeout}
	}
	return startLimit{total: max(timeout, 0), window: window}
}

func (l startLimit) String() string {
	switch {
	case l.window > 0 && l.total > 0:
		return fmt.Sprintf("stops after %s without load progress, timeout %s", l.window.Round(time.Second), l.total.Round(time.Second))
	case l.window > 0:
		return fmt.Sprintf("stops after %s without load progress", l.window.Round(time.Second))
	default:
		return fmt.Sprintf("timeout %s", l.total.Round(time.Second))
	}
}

// activityWindowsWithoutBytes bounds how long activity alone keeps a start
// alive: backend output, scope page faults/reclaim and RssFile count as
// progress only until the bytes-loaded figure has been flat for this many
// windows. A backend stuck in a chatty retry loop, or thrashing a model larger
// than its memory scope, still fails; a start that has read its weights keeps
// this many windows for upload, repacking and warm-up.
const activityWindowsWithoutBytes = 3

// startWatch is the readiness limit of one start, fed by the progress
// sampler.
type startWatch struct {
	limit startLimit
	start time.Time
	// lastProgress is the last growth of any load signal; lastBytes the last
	// growth of the bytes-loaded figure. Unix nanoseconds.
	lastProgress atomic.Int64
	lastBytes    atomic.Int64
}

func newStartWatch(limit startLimit, start time.Time) *startWatch {
	w := &startWatch{limit: limit, start: start}
	w.lastProgress.Store(start.UnixNano())
	w.lastBytes.Store(start.UnixNano())
	return w
}

// progressed records that a load signal grew at t; bytes says the
// bytes-loaded figure itself grew.
func (w *startWatch) progressed(t time.Time, bytes bool) {
	n := t.UnixNano()
	if n > w.lastProgress.Load() {
		w.lastProgress.Store(n)
	}
	if bytes && n > w.lastBytes.Load() {
		w.lastBytes.Store(n)
	}
}

func (w *startWatch) idle(now time.Time) time.Duration {
	return max(0, now.Sub(time.Unix(0, w.lastProgress.Load())))
}

func (w *startWatch) activityDeadline() time.Time {
	return time.Unix(0, w.lastBytes.Load()).Add(activityWindowsWithoutBytes * w.limit.window)
}

// deadline is when the start fails if nothing changes: the hard total, the
// last progress plus the window, or the activity bound, whichever is first.
func (w *startWatch) deadline() time.Time {
	var d time.Time
	if w.limit.total > 0 {
		d = w.start.Add(w.limit.total)
	}
	if w.limit.window > 0 {
		stall := time.Unix(0, w.lastProgress.Load()).Add(w.limit.window)
		if act := w.activityDeadline(); act.Before(stall) {
			stall = act
		}
		if d.IsZero() || stall.Before(d) {
			d = stall
		}
	}
	if d.IsZero() {
		d = w.start // no limit at all: the old zero-timeout behaviour
	}
	return d
}

// stalled says why the no-progress window ended the start, "" when it did not.
func (w *startWatch) stalled(now time.Time) string {
	if w.limit.window <= 0 {
		return ""
	}
	if w.idle(now) >= w.limit.window {
		return fmt.Sprintf("no load progress for %s", w.limit.window)
	}
	if !now.Before(w.activityDeadline()) {
		return fmt.Sprintf("no model bytes loaded for %s, only other backend activity", activityWindowsWithoutBytes*w.limit.window)
	}
	return ""
}

func (p *Process) waitReady(timeout time.Duration) error {
	return p.waitReadyWatch(newStartWatch(startLimit{total: timeout}, time.Now()))
}

// waitReadyWatch polls readiness until the watch's limit ends the start. With
// a no-progress window the deadline moves forward every time a load signal
// grows, so a slow load that is still reading is never cut off.
func (p *Process) waitReadyWatch(w *startWatch) error {
	client := &http.Client{}
	host := p.host
	if host == "" {
		host = "localhost"
	}
	urls := []string{
		fmt.Sprintf("http://%s:%d/health", host, p.Port),
		fmt.Sprintf("http://%s:%d/v1/models", host, p.Port),
	}
	for time.Now().Before(w.deadline()) {
		// Fail fast when the process dies during startup instead of polling
		// the health endpoint until the full (model-size-scaled) timeout.
		select {
		case <-p.done:
			err := p.waitResult()
			if err != nil {
				return fmt.Errorf("server process exited during startup: %v", err)
			}
			return fmt.Errorf("server process exited during startup")
		case <-p.startCanceled:
			return ErrStartCanceled
		default:
		}
		for _, url := range urls {
			remaining := time.Until(w.deadline())
			if remaining <= 0 {
				break
			}
			requestTimeout := min(2*time.Second, remaining)
			ctx, cancel := context.WithTimeout(context.Background(), requestTimeout)
			request, requestErr := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
			if requestErr != nil {
				cancel()
				return requestErr
			}
			resp, requestErr := client.Do(request)
			if requestErr == nil {
				statusCode := resp.StatusCode
				if strings.HasSuffix(url, "/health") {
					body, readErr := io.ReadAll(io.LimitReader(resp.Body, 64<<10))
					_ = resp.Body.Close()
					if readErr != nil {
						cancel()
						return fmt.Errorf("read server health: %w", readErr)
					}
					recognized, ready, stateErr := structuredHealthReadiness(body)
					if stateErr != nil {
						cancel()
						return stateErr
					}
					if recognized {
						cancel()
						if ready && statusCode == http.StatusOK {
							return nil
						}
						// A structured health endpoint is authoritative. Do not
						// fall through to /v1/models while it explicitly says the
						// engine is still loading.
						break
					}
				} else {
					_ = resp.Body.Close()
				}
				if statusCode == http.StatusOK {
					cancel()
					return nil
				}
			}
			cancel()
		}
		remaining := time.Until(w.deadline())
		if remaining <= 0 {
			break
		}
		timer := time.NewTimer(min(500*time.Millisecond, remaining))
		select {
		case <-p.done:
			timer.Stop()
			err := p.waitResult()
			if err != nil {
				return fmt.Errorf("server process exited during startup: %v", err)
			}
			return fmt.Errorf("server process exited during startup")
		case <-p.startCanceled:
			timer.Stop()
			return ErrStartCanceled
		case <-timer.C:
		}
	}
	if why := w.stalled(time.Now()); why != "" {
		return fmt.Errorf("timeout waiting for server on port %d: %s", p.Port, why)
	}
	return fmt.Errorf("timeout waiting for server on port %d", p.Port)
}

// structuredHealthReadiness recognizes engines whose HTTP health endpoint is
// live before their weights are ready. llama.cpp's {"status":"ok"} remains a
// generic successful health response; FreeToken-style maintenance states are
// authoritative, so "loading" must not be confused with "serving".
func structuredHealthReadiness(body []byte) (recognized, ready bool, err error) {
	var state struct {
		Status      string `json:"status"`
		Maintenance string `json:"maintenance"`
	}
	if len(body) == 0 || json.Unmarshal(body, &state) != nil {
		return false, false, nil
	}
	status := strings.ToLower(strings.TrimSpace(state.Status))
	maintenance := strings.ToLower(strings.TrimSpace(state.Maintenance))
	if status == "error" || maintenance == "error" || maintenance == "failed" {
		detail := strings.TrimSpace(string(body))
		if len(detail) > 512 {
			detail = detail[:512] + "..."
		}
		return true, false, fmt.Errorf("server health reported an error: %s", detail)
	}
	if maintenance != "" {
		return true, maintenance == "serving" || maintenance == "ready", nil
	}
	switch status {
	case "loading", "starting", "initializing", "warming":
		return true, false, nil
	default:
		// Preserve existing llama.cpp and community-backend behavior: a 200
		// response with no explicit lifecycle field is ready.
		return false, false, nil
	}
}

// Stop terminates the server process gracefully then forcefully.
func (p *Process) Stop() error {
	if p == nil {
		return nil
	}
	p.stopOnce.Do(func() {
		defer close(p.stopDone)
		defer untrackLive(p)
		p.captureMemoryStats()
		var scopeErr error
		scopeStopped := false
		if p.scopeUnit != "" {
			scopeErr = stopScopeUnit(p.scopeUnit, p.scopeMode)
			scopeStopped = scopeErr == nil
			if scopeStopped {
				scopeErr = nil
			}
		}
		// systemd already terminates every process in a scoped cgroup. Sending a
		// second process-group SIGTERM made llama-server abort its otherwise
		// clean shutdown ("Received second interrupt"). Use the direct fallback
		// only when no scope was stopped.
		if !scopeStopped {
			if p.cancel != nil {
				p.cancel()
			}
			if p.Cmd != nil && p.Cmd.Process != nil {
				killProcessTree(p.Cmd.Process.Pid)
			}
		}
		// Wait with timeout — don't block forever if process hangs during cleanup.
		select {
		case <-p.done:
			err := p.waitResult()
			// We just terminated the process tree ourselves, so a signal-derived
			// ExitError is the expected successful shutdown result. Propagating it
			// made daemon /stop return HTTP 500 even though the model was gone.
			var exitErr *exec.ExitError
			if errors.As(err, &exitErr) {
				p.stopErr = nil
			} else {
				p.stopErr = err
			}
		case <-time.After(15 * time.Second):
			if p.cancel != nil {
				p.cancel()
			}
			if p.Cmd != nil && p.Cmd.Process != nil {
				killProcessTree(p.Cmd.Process.Pid)
			}
			p.stopErr = fmt.Errorf("process did not exit within 15s")
		}
		// The backend has exited or has been force-killed; releasing the tie
		// also ends anything it left in its job.
		if p.releaseLifetime != nil {
			p.releaseLifetime()
		}
		if scopeStopped && p.cancel != nil {
			// Release the command context only after systemd has reaped the
			// process, so cancellation cannot become a duplicate signal.
			p.cancel()
		}
		if p.scopeUnit != "" {
			if err := stopScopeUnit(p.scopeUnit, p.scopeMode); err != nil && scopeErr == nil {
				scopeErr = err
			}
			if err := waitScopeUnitStopped(p.scopeUnit, p.scopeMode, 15*time.Second); err != nil && scopeErr == nil {
				scopeErr = err
			}
			// Failed transient scopes retain MemoryPeak/Result after their cgroup
			// disappears. Clear that retained unit only after captureMemoryStats.
			_ = resetFailedScopeUnit(p.scopeUnit, p.scopeMode)
		}
		if p.stopErr == nil && scopeErr != nil {
			p.stopErr = scopeErr
		}
	})
	<-p.stopDone
	return p.stopErr
}

// Kill forcefully tears down the backend and any platform scope. It is used
// when the user asks to force-quit while a graceful Stop is already in flight.
func (p *Process) Kill() {
	if p == nil {
		return
	}
	if p.scopeUnit != "" {
		_ = stopScopeUnit(p.scopeUnit, p.scopeMode)
		_ = waitScopeUnitStopped(p.scopeUnit, p.scopeMode, 5*time.Second)
	}
	if p.cancel != nil {
		p.cancel()
	}
	if p.Cmd != nil && p.Cmd.Process != nil {
		killProcessTree(p.Cmd.Process.Pid)
	}
	if p.releaseLifetime != nil {
		p.releaseLifetime()
	}
	untrackLive(p)
}

var scopeCounter atomic.Uint64

func nextScopeUnitName() string {
	return fmt.Sprintf("ggrun-backend-%d-%d.scope", os.Getpid(), scopeCounter.Add(1))
}

func (p *Process) waitResult() error {
	p.waitMu.RLock()
	defer p.waitMu.RUnlock()
	return p.waitErr
}

// ExitCode is the ended backend's status as a shell reports it: its exit code,
// or 128+n when signal n ended it. The memory-scope wrapper reports a
// signalled backend the same way, so both launch forms read alike. ok is false
// while the process has not been reaped.
func (p *Process) ExitCode() (code int, ok bool) {
	if p == nil || p.Cmd == nil {
		return 0, false
	}
	select {
	case <-p.done:
	default:
		return 0, false
	}
	state := p.Cmd.ProcessState
	if state == nil {
		return 0, false
	}
	if status, isWait := state.Sys().(syscall.WaitStatus); isWait && status.Signaled() {
		return 128 + int(status.Signal()), true
	}
	return state.ExitCode(), true
}

// IsRunning returns true if the process is still alive.
func (p *Process) IsRunning() bool {
	if p == nil || p.Cmd == nil || p.Cmd.Process == nil {
		return false
	}
	select {
	case <-p.done:
		return false
	default:
	}
	return isProcessAlive(p.Cmd.Process.Pid)
}

// QueryModels returns the models endpoint response.
func (p *Process) QueryModels() ([]byte, error) {
	host := p.host
	if host == "" {
		host = "localhost"
	}
	url := fmt.Sprintf("http://%s:%d/v1/models", host, p.Port)
	resp, err := http.Get(url)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()
	return io.ReadAll(resp.Body)
}

func stdoutIsTTY() bool {
	fi, err := os.Stdout.Stat()
	return err == nil && fi.Mode()&os.ModeCharDevice != 0
}

func streamLogsFromStart(tty bool, termOut, termErr io.Writer) bool {
	if !tty {
		return true
	}
	return dedicatedLogWriter(termOut, termErr)
}

func dedicatedLogWriter(termOut, termErr io.Writer) bool {
	return !sameFileWriter(termOut, os.Stdout) || !sameFileWriter(termErr, os.Stderr)
}

func logStartupEvent(enabled bool, w io.Writer, format string, args ...any) {
	if !enabled || w == nil {
		return
	}
	fmt.Fprintf(w, format+"\n", args...)
}

func sameFileWriter(w io.Writer, f *os.File) bool {
	of, ok := w.(*os.File)
	return ok && of == f
}

// lockedWriter serializes access to a destination that may be shared by
// multiple os/exec copy goroutines and startup-status reporting.
type lockedWriter struct {
	mu  *sync.Mutex
	dst io.Writer
}

func (w *lockedWriter) Write(p []byte) (int, error) {
	if w == nil || w.dst == nil {
		return len(p), nil
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.dst.Write(p)
}

// gatedWriter always captures to buf; it forwards to term only once live is set,
// so the backend's load-time log spam stays hidden behind the startup spinner
// until the server is ready (after which subsequent output streams through).
type gatedWriter struct {
	buf  *threadSafeBuffer
	term io.Writer
	live *atomic.Bool
}

func (g *gatedWriter) Write(p []byte) (int, error) {
	if g.buf != nil {
		g.buf.Write(p)
	}
	if g.live.Load() {
		return g.term.Write(p)
	}
	return len(p), nil
}

var spinnerFrames = []string{"|", "/", "-", "\\"}

const loadProgressLogEvery = 10 * time.Second

// loadSampleEvery is how often the load signals are sampled; tests shorten it.
var loadSampleEvery = time.Second

func loadingIntro(args []string, timeout time.Duration) string {
	return loadingIntroLimit(args, startLimit{total: timeout}, "[launch]")
}

func loadingIntroLimit(args []string, limit startLimit, tag string) string {
	path := modelPathFromArgs(args)
	name := filepath.Base(path)
	if name == "" || name == "." {
		name = "model"
	}
	_, total := modelShardPaths(path)
	if total > 0 {
		return fmt.Sprintf("%s loading %s (%s); overall start progress below (%s)",
			tag, name, formatGiB(total), limit)
	}
	return fmt.Sprintf("%s loading %s; overall start progress below (%s)", tag, name, limit)
}

// spinUntilReady reports overall model-start progress until health is ready.
// A TTY gets a single updating status line; the launch log always gets a
// newline snapshot about every 10s plus phase changes, so Claude/file launches
// still show elapsed time and ETA.
//
// It is also the only sampler of the load signals: every growth it sees moves
// the watch's no-progress deadline.
func spinUntilReady(stop <-chan struct{}, log *threadSafeBuffer, start time.Time, watch *startWatch, progress *loadProgressTracker, tty bool, logW io.Writer, logEvents bool, tag string) {
	t := time.NewTicker(loadSampleEvery)
	defer t.Stop()
	lastLine := ""
	lastLog := time.Time{}
	lastPhase := ""
	i := 0
	report := func() {
		logTail := ""
		if log != nil {
			logTail = log.Tail(64 * 1024)
		}
		now := time.Now()
		snap, grew, bytesGrew := progress.Sample(now)
		if grew {
			watch.progressed(now, bytesGrew)
		}
		view := statusLimit{total: watch.limit.total, window: watch.limit.window, idle: watch.idle(now)}
		status := startupStatusLimit(logTail, now.Sub(start), view, snap)
		phase := startupPhase(logTail)
		if tty {
			line := fitStatusLine(fmt.Sprintf("%s  %s", spinnerFrames[i%len(spinnerFrames)], status))
			if line != lastLine {
				fmt.Fprintf(os.Stderr, "\r\033[K%s", line)
				lastLine = line
			}
		}
		if lastLog.IsZero() || time.Since(lastLog) >= loadProgressLogEvery || phase != lastPhase {
			if logEvents {
				logStartupEvent(true, logW, "%s loading %s", tag, status)
			} else if !tty {
				fmt.Fprintf(os.Stderr, "%s loading %s\n", tag, status)
			}
			lastLog = time.Now()
			lastPhase = phase
		}
		i++
	}
	report()
	for {
		select {
		case <-stop:
			return
		case <-t.C:
			report()
		}
	}
}

func fitStatusLine(line string) string {
	line = strings.Join(strings.Fields(line), " ")
	cols := terminalColumns()
	if cols <= 1 {
		return ""
	}
	max := cols - 1
	runes := []rune(line)
	if len(runes) <= max {
		return line
	}
	if max <= 3 {
		return string(runes[:max])
	}
	return string(runes[:max-3]) + "..."
}

func terminalColumns() int {
	if cols := terminalColumnsOS(); cols > 0 {
		return cols
	}
	if v, err := strconv.Atoi(os.Getenv("COLUMNS")); err == nil && v > 0 {
		return v
	}
	return 100
}

type loadProgress struct {
	// Done of Total bytes had to be read; Cached bytes were already in page
	// cache when the start began and are not part of Total.
	Done   int64
	Total  int64
	Cached int64
	// Taken is the growth of the backend's resident memory since its first
	// sample, clamped to the expected bytes (Total + Cached). It shows cached
	// pages the backend re-reads after they were evicted.
	Taken int64
	// Rate is the recent byte rate, RateKnown once samples span enough time.
	Rate      float64
	RateKnown bool
}

// statusLimit is what the status line says about how the start can end.
type statusLimit struct {
	total, window, idle time.Duration
}

// loadIdleShown is the silence after which the status line names it.
const loadIdleShown = 10 * time.Second

func startupStatus(logText string, elapsed, timeout time.Duration, progress loadProgress) string {
	return startupStatusLimit(logText, elapsed, statusLimit{total: timeout}, progress)
}

func startupStatusLimit(logText string, elapsed time.Duration, limit statusLimit, progress loadProgress) string {
	parts := make([]string, 0, 5)
	pct := 0
	if (progress.Total > 0 && progress.Done > 0) || progress.Taken > 0 {
		pct = progressPercent(progress)
		parts = append(parts, fmt.Sprintf("%s %3d%%", progressBar(pct, 20), pct))
	}
	phase := startupPhase(logText)
	if progress.Total > 0 && progress.Done >= progress.Total {
		phase = "initializing model (weights read)"
	} else if pct >= 95 && phase == "loading model weights" {
		phase = "finalizing model load (most weights read)"
	}
	if progress.Total <= 0 && progress.Cached > 0 {
		phase += " (weights already in page cache)"
	}
	parts = append(parts, phase)
	elapsedText := elapsed.Round(time.Second).String()
	switch {
	case limit.window > 0 && limit.idle >= loadIdleShown:
		parts = append(parts, fmt.Sprintf("elapsed %s (no load progress for %s of %s)", elapsedText,
			limit.idle.Round(time.Second), limit.window.Round(time.Second)))
	case limit.window > 0:
		parts = append(parts, fmt.Sprintf("elapsed %s (stops after %s without progress)", elapsedText, limit.window.Round(time.Second)))
	case limit.total > 0:
		parts = append(parts, fmt.Sprintf("elapsed %s (limit %s)", elapsedText, limit.total.Round(time.Second)))
	default:
		parts = append(parts, fmt.Sprintf("elapsed %s", elapsedText))
	}
	if eta := loadETA(elapsed, progress); eta > 0 {
		parts = append(parts, fmt.Sprintf("eta ~%s", eta))
	}
	if progress.Total > 0 && progress.Done > 0 {
		read := fmt.Sprintf("read %s/%s", formatLoadBytes(progress.Done), formatLoadBytes(progress.Total))
		if progress.Cached > 0 {
			read += fmt.Sprintf(" (+%s cached before start)", formatLoadBytes(progress.Cached))
		}
		parts = append(parts, read)
	}
	if progress.Taken > progress.Done {
		parts = append(parts, fmt.Sprintf("backend memory +%s/%s", formatLoadBytes(progress.Taken), formatLoadBytes(progress.Total+progress.Cached)))
	}
	if line := latestBackendLine(logText); line != "" {
		parts = append(parts, truncateStatus(line, 90))
	}
	return strings.Join(parts, " | ")
}

func loadETA(elapsed time.Duration, p loadProgress) time.Duration {
	if p.Total <= 0 || p.Done <= 0 || p.Done >= p.Total {
		return 0
	}
	rate := p.Rate
	if !p.RateKnown {
		// No recent window yet: the average since the start.
		sec := elapsed.Seconds()
		if sec < 2 {
			return 0
		}
		rate = float64(p.Done) / sec
	}
	if rate < 1024 {
		return 0
	}
	remain := time.Duration(float64(p.Total-p.Done) / rate * float64(time.Second)).Round(time.Second)
	if remain < time.Second {
		return 0
	}
	return remain
}

// progressPercent is the larger of the bytes read of those not cached at the
// start and the backend's resident growth of all expected bytes.
func progressPercent(p loadProgress) int {
	pct := 0
	if p.Total > 0 && p.Done > 0 {
		pct = int((p.Done * 100) / p.Total)
	}
	if expected := p.Total + p.Cached; p.Taken > 0 && expected > 0 {
		pct = max(pct, int((p.Taken*100)/expected))
	}
	if pct >= 100 || (p.Total > 0 && p.Done >= p.Total) {
		// This status line exists only while the health endpoint is not ready.
		// Reading every model byte is followed by tensor upload, allocation and
		// graph initialization, so 100% here would be a false completion claim.
		return 99
	}
	return pct
}

func progressBar(percent, width int) string {
	if width <= 0 {
		return "[]"
	}
	if percent < 0 {
		percent = 0
	}
	if percent > 100 {
		percent = 100
	}
	filled := (percent*width + 50) / 100
	if filled > width {
		filled = width
	}
	return "[" + strings.Repeat("#", filled) + strings.Repeat("-", width-filled) + "]"
}

func formatGiB(n int64) string {
	if n < 0 {
		n = 0
	}
	return fmt.Sprintf("%.1fGiB", float64(n)/(1024*1024*1024))
}

func latestBackendLine(logText string) string {
	lines := strings.Split(strings.TrimSpace(logText), "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		line := strings.TrimSpace(lines[i])
		if line == "" {
			continue
		}
		line = strings.Join(strings.Fields(line), " ")
		return line
	}
	return ""
}

func truncateStatus(s string, max int) string {
	if max <= 0 || len(s) <= max {
		return s
	}
	if max <= 3 {
		return s[:max]
	}
	return s[:max-3] + "..."
}

// startupPhase turns the backend's recent log output into a short status label.
func startupPhase(logText string) string {
	l := strings.ToLower(logText)
	switch {
	case strings.Contains(l, "server is listening"), strings.Contains(l, "model loaded"):
		return "finishing startup"
	case strings.Contains(l, "warming up"):
		return "warming up the model"
	case strings.Contains(l, "load_tensors"), strings.Contains(l, "loading model"):
		return "loading model weights"
	case strings.Contains(l, "pinned host memory"), strings.Contains(l, "allocating"):
		return "pinning host memory (large MoE; can take a few minutes)"
	default:
		return "starting backend"
	}
}

// tailLines returns the last n lines of s (for dumping backend output on failure).
func tailLines(s string, n int) string {
	lines := strings.Split(strings.TrimRight(s, "\n"), "\n")
	if len(lines) > n {
		lines = lines[len(lines)-n:]
	}
	return strings.Join(lines, "\n")
}

type loadProgressTracker struct {
	pid int
	// paths maps each shard, resolved through symlinks, to its size.
	paths    map[string]int64
	total    int64
	observed map[string]int64
	// Backend initialization may reopen or seek the same shard, so the current
	// fd offsets can move backwards. Never regress the user-visible progress.
	maxDone int64

	readers loadSignalReaders
	shards  *shardCache
	// scopeUnit is the backend's systemd scope, empty when uncontained; its
	// memory.stat counters are read only from that scope's own cgroup.
	scopeUnit string
	cgroup    string
	log       *threadSafeBuffer
	hi        loadSignals
	samples   []progressSample
	// rssBase is the family's first VmRSS reading, -1 before it; taken is
	// the high-water growth above it, clamped to the expected bytes.
	rssBase, taken int64
}

type progressSample struct {
	at   time.Time
	done int64
}

// loadRateSpan is how far back the recent rate (and the ETA) looks.
const loadRateSpan = 20 * time.Second

// newLoadProgressTrackerWith opens the model shards for cachestat before the
// backend starts, so the baseline is the page cache the load found. Lazy
// ranges leave the expected bytes and the counted page cache.
func newLoadProgressTrackerWith(pid int, args []string, readers loadSignalReaders, scopeUnit string, log *threadSafeBuffer, lazy ...ShardRange) *loadProgressTracker {
	argvPaths, total := modelShardPaths(modelPathFromArgs(args))
	paths, open := resolveShardPaths(argvPaths, lazy)
	for _, shard := range open {
		if len(shard.lazy) > 0 {
			_, kept := keptSpans(shard.size, shard.lazy)
			total -= shard.size - kept
		}
	}
	t := &loadProgressTracker{pid: pid, paths: paths, total: total, observed: map[string]int64{},
		readers: readers, scopeUnit: scopeUnit, log: log, hi: unknownLoadSignals(), rssBase: -1}
	if total > 0 {
		t.shards = openShardCaches(open, readers.openCachestat)
	}
	return t
}

// Close releases the shard descriptors opened for cachestat.
func (t *loadProgressTracker) Close() {
	if t != nil {
		t.shards.Close()
	}
}

// Sample reads every load signal once. It returns the user-visible progress,
// whether any signal grew since the previous sample, and whether the
// bytes-loaded figure itself grew.
//
// Bytes loaded = max(cachestat growth, family read_bytes), clamped to what
// had to be read and never moving backwards. Without cachestat the family's
// RssFile stands in (correct without memory pressure, it stalls at a cgroup
// limit); without /proc, today's fd-offset/rchar figure.
func (t *loadProgressTracker) Sample(now time.Time) (loadProgress, bool, bool) {
	if t == nil {
		return loadProgress{}, false, false
	}
	sig := unknownLoadSignals()
	var pids []int
	if t.pid > 0 {
		pids = processFamilyPIDsIn(t.procRoot(), t.pid)
		sig.ReadBytes = familySum(t.procRoot(), pids, "io", "read_bytes", 1)
		sig.RssFile = familySum(t.procRoot(), pids, "status", "RssFile", 1024)
		sig.Rss = familySum(t.procRoot(), pids, "status", "VmRSS", 1024)
		if t.cgroup == "" {
			t.cgroup = scopeCgroupPath(t.procRoot(), pids, t.scopeUnit)
		}
		sig.ScopeEvents = scopeMemoryEvents(t.readers.cgroupRoot, t.cgroup)
	}
	if t.log != nil {
		sig.LogBytes = int64(t.log.Written())
	}
	sig.Cached, sig.CacheGrowth = t.shards.delta()
	if t.total > 0 && t.shards == nil && sig.RssFile < 0 && len(pids) > 0 {
		sig.Legacy = t.fdPositions(pids)
		if sig.Legacy == 0 {
			for _, pid := range pids {
				if v := procRCharIn(t.procRoot(), pid); v > sig.Legacy {
					sig.Legacy = v
				}
			}
		}
	}
	grew := sig.grewFrom(&t.hi)
	if t.total <= 0 {
		return loadProgress{}, grew, false
	}

	need, cached := t.total, int64(0)
	var done int64
	switch {
	case t.shards != nil:
		// Pages already cached at the start are not read again: count them
		// apart, so a warm load is not a bar that never closes.
		cached = min(t.shards.baseCache, t.total)
		need = t.total - cached
		done = max(sig.Cached, sig.CacheGrowth, sig.ReadBytes)
	case sig.RssFile >= 0:
		// The fallbacks below see whole files: under lazy ranges, table
		// pages and offsets past a table count, so the figure can run ahead
		// of the reduced total. It still ends at the total like any figure.
		done = max(sig.RssFile, sig.ReadBytes)
	default:
		done = max(sig.Legacy, 0)
	}
	done = min(max(done, 0), need)
	bytesGrew := done > t.maxDone
	if done < t.maxDone {
		done = t.maxDone
	} else {
		t.maxDone = done
	}
	// Pages that were cached at the start but are evicted and read again
	// leave the page-cache counts flat (a re-read page displaces another),
	// and on FUSE read_bytes stays flat too. What the backend takes into its
	// memory still grows: its VmRSS high-water above the first reading is
	// shown as taken. It is activity, not model bytes (grewFrom counts its
	// growth): a stuck backend that keeps allocating still ends at the
	// activity bound.
	if sig.Rss >= 0 {
		if t.rssBase < 0 {
			t.rssBase = sig.Rss
		}
		t.taken = max(t.taken, min(sig.Rss-t.rssBase, t.total))
	}
	p := loadProgress{Done: done, Total: need, Cached: cached, Taken: t.taken}
	p.Rate, p.RateKnown = t.recentRate(now, done)
	return p, grew || bytesGrew, bytesGrew
}

// recentRate is the byte rate over the last loadRateSpan, known once the
// samples span two seconds. An ETA from the whole elapsed time would stay
// optimistic after a stall and pessimistic after a slow start.
func (t *loadProgressTracker) recentRate(now time.Time, done int64) (float64, bool) {
	t.samples = append(t.samples, progressSample{at: now, done: done})
	cut := 0
	for cut < len(t.samples)-2 && now.Sub(t.samples[cut+1].at) >= loadRateSpan {
		cut++
	}
	t.samples = t.samples[cut:]
	first := t.samples[0]
	span := now.Sub(first.at).Seconds()
	if span < 2 {
		return 0, false
	}
	return float64(done-first.done) / span, true
}

func (t *loadProgressTracker) fdPositions(pids []int) int64 {
	byPath := map[string]int64{}
	for _, pid := range pids {
		dir := filepath.Join(t.procRoot(), strconv.Itoa(pid), "fd")
		entries, err := os.ReadDir(dir)
		if err != nil {
			continue
		}
		for _, entry := range entries {
			fd := entry.Name()
			target, err := os.Readlink(filepath.Join(dir, fd))
			if err != nil {
				continue
			}
			size, ok := t.paths[target]
			if !ok {
				continue
			}
			pos := fdPositionIn(t.procRoot(), pid, fd)
			if pos > size {
				pos = size
			}
			if pos > byPath[target] {
				byPath[target] = pos
			}
		}
	}
	return t.recordPositions(byPath)
}

func (t *loadProgressTracker) procRoot() string {
	if t.readers.procRoot == "" {
		return "/proc"
	}
	return t.readers.procRoot
}

func processFamilyPIDsIn(procRoot string, root int) []int {
	if root <= 0 {
		return nil
	}
	if procRoot == "" {
		procRoot = "/proc"
	}
	entries, err := os.ReadDir(procRoot)
	if err != nil {
		return []int{root}
	}
	children := map[int][]int{}
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		pid, err := strconv.Atoi(entry.Name())
		if err != nil {
			continue
		}
		ppid := procPPidIn(procRoot, pid)
		if ppid > 0 {
			children[ppid] = append(children[ppid], pid)
		}
	}
	seen := map[int]bool{root: true}
	out := []int{root}
	queue := []int{root}
	for len(queue) > 0 {
		pid := queue[0]
		queue = queue[1:]
		for _, child := range children[pid] {
			if seen[child] {
				continue
			}
			seen[child] = true
			out = append(out, child)
			queue = append(queue, child)
		}
	}
	return out
}

func procPPidIn(procRoot string, pid int) int {
	f, err := os.Open(filepath.Join(procRoot, strconv.Itoa(pid), "status"))
	if err != nil {
		return 0
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "PPid:") {
			continue
		}
		v := strings.TrimSpace(strings.TrimPrefix(line, "PPid:"))
		ppid, err := strconv.Atoi(v)
		if err == nil {
			return ppid
		}
	}
	return 0
}

// recordPositions retains the maximum observed offset for every shard. llama.cpp
// may close shard N before opening shard N+1; summing only currently open file
// descriptors made progress fall backwards and then freeze for all later shards.
func (t *loadProgressTracker) recordPositions(current map[string]int64) int64 {
	if t.observed == nil {
		t.observed = map[string]int64{}
	}
	for path, pos := range current {
		size, ok := t.paths[path]
		if !ok {
			continue
		}
		if pos > size {
			pos = size
		}
		if pos > t.observed[path] {
			t.observed[path] = pos
		}
	}
	var done int64
	for _, pos := range t.observed {
		done += pos
	}
	return done
}

func fdPositionIn(procRoot string, pid int, fd string) int64 {
	f, err := os.Open(filepath.Join(procRoot, strconv.Itoa(pid), "fdinfo", fd))
	if err != nil {
		return 0
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "pos:") {
			continue
		}
		v := strings.TrimSpace(strings.TrimPrefix(line, "pos:"))
		n, err := strconv.ParseInt(v, 10, 64)
		if err == nil {
			return n
		}
	}
	return 0
}

func procRCharIn(procRoot string, pid int) int64 {
	if procRoot == "" {
		procRoot = "/proc"
	}
	f, err := os.Open(filepath.Join(procRoot, strconv.Itoa(pid), "io"))
	if err != nil {
		return 0
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "rchar:") {
			continue
		}
		v := strings.TrimSpace(strings.TrimPrefix(line, "rchar:"))
		n, err := strconv.ParseInt(v, 10, 64)
		if err == nil {
			return n
		}
	}
	return 0
}

func modelPathFromArgs(args []string) string {
	for i, arg := range args {
		if arg == "-m" || arg == "--model" {
			if i+1 < len(args) {
				return args[i+1]
			}
			return ""
		}
		if strings.HasPrefix(arg, "-m=") {
			return strings.TrimPrefix(arg, "-m=")
		}
		if strings.HasPrefix(arg, "--model=") {
			return strings.TrimPrefix(arg, "--model=")
		}
	}
	return ""
}

var splitGGUFName = regexp.MustCompile(`(?i)^(.*)-([0-9]+)-of-([0-9]+)\.gguf$`)

func modelShardPaths(modelPath string) (map[string]int64, int64) {
	paths := map[string]int64{}
	if modelPath == "" {
		return paths, 0
	}
	dir := filepath.Dir(modelPath)
	base := filepath.Base(modelPath)
	match := splitGGUFName.FindStringSubmatch(base)
	if match != nil {
		totalParts, err := strconv.Atoi(match[3])
		if err == nil && totalParts > 0 {
			var total int64
			for i := 1; i <= totalParts; i++ {
				name := fmt.Sprintf("%s-%0*d-of-%s.gguf", match[1], len(match[2]), i, match[3])
				path := filepath.Join(dir, name)
				if info, err := os.Stat(path); err == nil && !info.IsDir() {
					paths[path] = info.Size()
					total += info.Size()
				}
			}
			if total > 0 {
				return paths, total
			}
		}
	}
	if info, err := os.Stat(modelPath); err == nil && !info.IsDir() {
		paths[modelPath] = info.Size()
		return paths, info.Size()
	}
	return paths, 0
}
