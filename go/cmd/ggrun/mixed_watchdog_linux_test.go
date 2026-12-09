//go:build linux

package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/server"
)

// Neutral card addresses and limits; nothing here is a real host.
const (
	wdCardA = "0000:0d:00.0"
	wdCardB = "0000:0e:00.0"
)

var wdLimits = mixedThermalLimits{JunctionStopC: 90, JunctionCritMarginC: 15, MemStopC: 80, MaxCapW: 100}

// Fake amdgpu sysfs: one hwmon directory per card under a fixture root.
type fakeCard struct {
	root, pci string
}

func (c fakeCard) hwmon() string {
	return filepath.Join(c.root, "sys", "bus", "pci", "devices", c.pci, "hwmon", "hwmon3")
}

// set replaces a sensor file in one rename, as a sysfs read is atomic.
func (c fakeCard) set(t *testing.T, name string, value int) {
	t.Helper()
	if err := os.MkdirAll(c.hwmon(), 0o755); err != nil {
		t.Fatal(err)
	}
	tmp := filepath.Join(c.root, ".set-"+name)
	if err := os.WriteFile(tmp, []byte(strconv.Itoa(value)+"\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(tmp, filepath.Join(c.hwmon(), name)); err != nil {
		t.Fatal(err)
	}
}

// newFakeCard writes a cool card at a cap below the limit with the given
// critical junction temperature.
func newFakeCard(t *testing.T, root, pci string, critJ int) fakeCard {
	t.Helper()
	c := fakeCard{root, pci}
	c.set(t, "temp1_input", 40000)
	c.set(t, "temp2_input", 45000)
	c.set(t, "temp3_input", 42000)
	c.set(t, "temp2_crit", critJ*1000)
	c.set(t, "power1_cap", 90000000)
	writeSysfs(t, filepath.Join(root, "sys", "bus", "pci", "devices", pci), "mem_info_vram_used", strconv.Itoa(10<<20))
	return c
}

func TestMixedCardLimits(t *testing.T) {
	root := t.TempDir()
	newFakeCard(t, root, wdCardA, 110)
	newFakeCard(t, root, wdCardB, 100)
	a, err := mixedCardLimits(root, wdCardA, wdLimits)
	if err != nil || a.StopJ != 90 || a.StopM != 80 || a.CapW != 100 {
		t.Fatalf("first card: %+v %v", a, err)
	}
	// Per card: the margin below a lower critical value wins over the ceiling.
	b, err := mixedCardLimits(root, wdCardB, wdLimits)
	if err != nil || b.StopJ != 85 {
		t.Fatalf("second card: %+v %v", b, err)
	}
	// The margin alone, or the ceiling alone.
	if c, err := mixedCardLimits(root, wdCardB, mixedThermalLimits{JunctionCritMarginC: 10}); err != nil || c.StopJ != 90 || c.StopM != 0 || c.CapW != 0 {
		t.Fatalf("margin only: %+v %v", c, err)
	}
	if c, err := mixedCardLimits(root, wdCardB, mixedThermalLimits{JunctionStopC: 70}); err != nil || c.StopJ != 70 {
		t.Fatalf("ceiling only: %+v %v", c, err)
	}
	// A margin with no critical value gives no stop: refused.
	if err := os.Remove(filepath.Join(fakeCard{root, wdCardB}.hwmon(), "temp2_crit")); err != nil {
		t.Fatal(err)
	}
	if _, err := mixedCardLimits(root, wdCardB, wdLimits); err == nil || !strings.Contains(err.Error(), "temp2_crit") {
		t.Fatalf("missing crit: %v", err)
	}
	// Without the margin the card needs no critical value.
	if _, err := mixedCardLimits(root, wdCardB, mixedThermalLimits{JunctionStopC: 90}); err != nil {
		t.Fatalf("ceiling without crit: %v", err)
	}
	if _, err := mixedCardLimits(root, "0000:7f:00.0", wdLimits); err == nil {
		t.Fatal("a missing card must be refused")
	}
}

func TestMixedCheckCards(t *testing.T) {
	root := t.TempDir()
	c := newFakeCard(t, root, wdCardA, 110)
	if _, err := mixedCheckCards(root, []string{c.pci}, wdLimits); err != nil {
		t.Fatalf("normal card refused: %v", err)
	}
	for _, tc := range []struct {
		file  string
		value int
		want  string
	}{
		{"power1_cap", 180000000, "power cap 180 W > 100 W"},
		{"power1_cap", 100500000, "power cap 100.5 W > 100 W"},
		{"temp2_input", 90000, "junction 90 C >= stop 90 C"},
		{"temp3_input", 80000, "memory 80 C >= stop 80 C"},
		{"temp2_input", 0, "temp2_input unreadable"},
	} {
		c := newFakeCard(t, root, wdCardA, 110)
		c.set(t, tc.file, tc.value)
		if _, err := mixedCheckCards(root, []string{c.pci}, wdLimits); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s=%d: %v, want %q", tc.file, tc.value, err, tc.want)
		}
	}
	// A sensor no limit watches is never read: a hot memory with no memory
	// stop passes.
	c = newFakeCard(t, root, wdCardA, 110)
	c.set(t, "temp3_input", 120000)
	if _, err := mixedCheckCards(root, []string{c.pci}, mixedThermalLimits{JunctionStopC: 90}); err != nil {
		t.Fatalf("unwatched sensor: %v", err)
	}
}

// startTarget starts a stand-in backend. ignoreSignals makes it ignore
// SIGINT and SIGTERM, so only SIGKILL ends it.
func startTarget(t *testing.T, ignoreSignals bool) *exec.Cmd {
	t.Helper()
	script := "exec sleep 60"
	if ignoreSignals {
		script = "trap '' INT TERM; exec sleep 60"
	}
	cmd := exec.Command("sh", "-c", script)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	done := make(chan struct{})
	go func() { _ = cmd.Wait(); close(done) }()
	t.Cleanup(func() { _ = cmd.Process.Kill(); <-done })
	// Let sh exec sleep (and set its traps) before the test signals it.
	time.Sleep(150 * time.Millisecond)
	return cmd
}

type syncBuilder struct {
	mu sync.Mutex
	b  strings.Builder
}

func (s *syncBuilder) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.Write(p)
}

func (s *syncBuilder) String() string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.b.String()
}

// runWatchdogAsync starts the loop and returns its exit code channel once it
// armed (or ended).
func runWatchdogAsync(t *testing.T, root string, pid int, cards []string, trip string) (<-chan int, *syncBuilder) {
	t.Helper()
	log := &syncBuilder{}
	armed := make(chan struct{})
	code := make(chan int, 1)
	go func() {
		code <- runWatchdog(watchdogConfig{PID: pid, Cards: cards, Root: root, Limits: wdLimits, Interval: 20 * time.Millisecond,
			Grace: 300 * time.Millisecond, Log: log, TripFile: trip, Armed: func() { close(armed) }})
	}()
	select {
	case <-armed:
	case c := <-code:
		code <- c
	case <-time.After(5 * time.Second):
		t.Fatal("watchdog never armed")
	}
	return code, log
}

func waitCode(t *testing.T, code <-chan int) int {
	t.Helper()
	select {
	case c := <-code:
		return c
	case <-time.After(10 * time.Second):
		t.Fatal("watchdog did not end")
	}
	return -1
}

func alive(pid int) bool { return procStartTime(pid) != "" }

// Each trip stops the watched backend, and only it: a bystander process
// keeps running in every case.
func TestWatchdogScenarios(t *testing.T) {
	cases := []struct {
		name    string
		ignore  bool
		breakIt func(t *testing.T, root string, cards []fakeCard)
		code    int
		message string
	}{
		{"hot junction on the second card", false, func(t *testing.T, root string, c []fakeCard) { c[1].set(t, "temp2_input", 85000) }, wdExitTemp, wdCardB + " junction 85 C >= stop 85 C"},
		{"hot memory, backend ignores INT and TERM", true, func(t *testing.T, root string, c []fakeCard) { c[0].set(t, "temp3_input", 81000) }, wdExitTemp, "memory 81 C >= stop 80 C"},
		{"card fell off the bus", false, func(t *testing.T, root string, c []fakeCard) {
			if err := os.RemoveAll(filepath.Join(root, "sys", "bus", "pci", "devices", c[0].pci)); err != nil {
				t.Fatal(err)
			}
		}, wdExitUnreadable, "sensors unreadable: " + wdCardA},
		{"unreadable sensor", false, func(t *testing.T, root string, c []fakeCard) {
			writeSysfs(t, c[1].hwmon(), "temp3_input", "garbage")
		}, wdExitUnreadable, wdCardB + " temp3_input unreadable"},
		{"cap raised", false, func(t *testing.T, root string, c []fakeCard) { c[0].set(t, "power1_cap", 180000000) }, wdExitCap, "power cap 180 W > 100 W"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			root := t.TempDir()
			cards := []fakeCard{newFakeCard(t, root, wdCardA, 110), newFakeCard(t, root, wdCardB, 100)}
			target := startTarget(t, tc.ignore)
			bystander := startTarget(t, false)
			trip := filepath.Join(t.TempDir(), "trip")
			code, log := runWatchdogAsync(t, root, target.Process.Pid, []string{wdCardA, wdCardB}, trip)
			time.Sleep(100 * time.Millisecond)
			if !alive(target.Process.Pid) {
				t.Fatal("target stopped while the cards were normal")
			}
			tc.breakIt(t, root, cards)
			if got := waitCode(t, code); got != tc.code {
				t.Fatalf("exit %d, want %d\n%s", got, tc.code, log.String())
			}
			if alive(target.Process.Pid) {
				t.Fatal("target still running")
			}
			if !alive(bystander.Process.Pid) {
				t.Fatal("a process the watchdog does not own was stopped")
			}
			if l := log.String(); !strings.Contains(l, "STOP: ") || !strings.Contains(l, tc.message) || !strings.Contains(l, strconv.Itoa(target.Process.Pid)) {
				t.Fatalf("log lacks %q:\n%s", tc.message, l)
			}
			if tc.ignore && !strings.Contains(log.String(), "killed") {
				t.Fatalf("a backend that ignores INT and TERM must end by SIGKILL:\n%s", log.String())
			}
			if data, err := os.ReadFile(trip); err != nil || !strings.Contains(string(data), tc.message) {
				t.Fatalf("trip file: %q %v", data, err)
			}
		})
	}
}

func TestWatchdogNormalRun(t *testing.T) {
	root := t.TempDir()
	c := newFakeCard(t, root, wdCardA, 110)
	target := startTarget(t, false)
	trip := filepath.Join(t.TempDir(), "trip")
	code, log := runWatchdogAsync(t, root, target.Process.Pid, []string{c.pci}, trip)
	time.Sleep(200 * time.Millisecond)
	_ = target.Process.Signal(syscall.SIGTERM)
	if got := waitCode(t, code); got != wdExitServerGone {
		t.Fatalf("exit %d", got)
	}
	if _, err := os.Stat(trip); err == nil {
		t.Fatal("trip file on a normal end")
	}
	if !strings.Contains(log.String(), "watching "+wdCardA+": stop at junction 90 C, memory 80 C, cap above 100 W") {
		t.Fatalf("log: %s", log.String())
	}
}

// A pid whose start time is not the one ggrun read was reused: the watchdog
// refuses and stops nothing.
func TestWatchdogRefusesAReusedPID(t *testing.T) {
	root := t.TempDir()
	newFakeCard(t, root, wdCardA, 110)
	target := startTarget(t, false)
	log := &syncBuilder{}
	got := runWatchdog(watchdogConfig{PID: target.Process.Pid, Cards: []string{wdCardA}, Root: root, Limits: wdLimits,
		Interval: 20 * time.Millisecond, Grace: 300 * time.Millisecond, Log: log, Start: "1",
		Armed: func() { t.Error("armed for a reused pid") }})
	if got != wdExitRefused || !alive(target.Process.Pid) || !strings.Contains(log.String(), "nothing is stopped") {
		t.Fatalf("exit %d alive %v log %q", got, alive(target.Process.Pid), log.String())
	}
}

// Trip files are per launch (pid and start time); the file of an ended
// launch is removed, the file of a running one stays.
func TestMixedTripFiles(t *testing.T) {
	dir := t.TempDir()
	own := mixedTripFile(dir, os.Getpid(), procStartTime(os.Getpid()))
	reused := mixedTripFile(dir, os.Getpid(), "1")
	other := filepath.Join(dir, "mixed-trip-12")
	for _, f := range []string{own, reused, other} {
		if err := os.WriteFile(f, []byte("hot\n"), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	removeStaleTripFiles(dir)
	if _, err := os.Stat(own); err != nil {
		t.Fatalf("the running launch's trip file was removed: %v", err)
	}
	for _, f := range []string{reused, other} {
		if _, err := os.Stat(f); err == nil {
			t.Fatalf("stale %s kept", f)
		}
	}
}

func TestWatchdogRefusesToArmAndStopsTheBackend(t *testing.T) {
	root := t.TempDir()
	newFakeCard(t, root, wdCardA, 110)
	target := startTarget(t, false)
	log := &syncBuilder{}
	got := runWatchdog(watchdogConfig{PID: target.Process.Pid, Cards: []string{wdCardA, wdCardB}, Root: root, Limits: wdLimits,
		Interval: 20 * time.Millisecond, Grace: 300 * time.Millisecond, Log: log,
		Armed: func() { t.Error("armed without the second card") }})
	if got != wdExitRefused || alive(target.Process.Pid) || !strings.Contains(log.String(), "cannot arm") {
		t.Fatalf("exit %d alive %v log %q", got, alive(target.Process.Pid), log.String())
	}
}

// The off switch: with no limit configured, or with the mode off, no guard
// is installed and the server's start hooks stay nil (today's launch).
func TestMixedGuardOffLeavesTheStartHooksNil(t *testing.T) {
	oldPre, oldGuard := server.PreStartCheck, server.StartGuard
	t.Cleanup(func() { server.PreStartCheck, server.StartGuard = oldPre, oldGuard })
	server.PreStartCheck, server.StartGuard = nil, nil
	sel := &vendorSelection{Mixed: true, Devices: []vendorDevice{{Row: "Vulkan0", Display: devDisplay(wdCardA, "amd")}}}
	for name, c := range map[string]struct {
		req    *launchRequest
		limits mixedThermalLimits
	}{
		"no limits":     {&launchRequest{MixedVendorVulkan: true, vendorSelection: sel}, mixedThermalLimits{}},
		"mode off":      {&launchRequest{vendorSelection: sel}, wdLimits},
		"no AMD card":   {&launchRequest{MixedVendorVulkan: true, vendorSelection: &vendorSelection{Mixed: true, Devices: []vendorDevice{{Row: "Vulkan0", Display: devDisplay(wdCardA, "nvidia")}}}}, wdLimits},
		"nil selection": {&launchRequest{MixedVendorVulkan: true}, wdLimits},
	} {
		if err := installMixedGuard(c.req, c.limits, t.TempDir()); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if server.PreStartCheck != nil || server.StartGuard != nil {
			t.Fatalf("%s: start hooks set", name)
		}
	}
	if code := mixedWatchdogMain([]string{"--pid", strconv.Itoa(os.Getpid()), "--card", wdCardA}); code != wdExitRefused {
		t.Fatalf("a watchdog with no limit must refuse to run: exit %d", code)
	}
}

// The real process path: ggrun's guard starts this test binary as the
// watchdog (TestMain dispatches __mixed-watchdog), waits for it to arm, and
// stops the backend when the watchdog trips or dies.
func TestMixedGuardProcess(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	waitGone := func(pid int) bool {
		for i := 0; i < 300; i++ {
			if !alive(pid) {
				return true
			}
			time.Sleep(50 * time.Millisecond)
		}
		return false
	}
	var stopMu sync.Mutex // stopBackend runs in the guard's goroutine
	stoppedPIDs := func(stopped *[]int) []int {
		stopMu.Lock()
		defer stopMu.Unlock()
		return append([]int(nil), *stopped...)
	}
	newGuard := func(root string, stopped *[]int) *mixedGuard {
		dir := t.TempDir()
		return &mixedGuard{cards: []string{wdCardA}, limits: wdLimits, root: root, exe: exe, logDir: dir, armWait: 10 * time.Second,
			tripFile: filepath.Join(dir, "trip"), stopBackend: func(p *server.Process) {
				stopMu.Lock()
				*stopped = append(*stopped, p.Cmd.Process.Pid)
				stopMu.Unlock()
				_ = p.Cmd.Process.Kill()
			}}
	}

	t.Run("trip", func(t *testing.T) {
		root := t.TempDir()
		c := newFakeCard(t, root, wdCardA, 110)
		var stopped []int
		g := newGuard(root, &stopped)
		target := startTarget(t, false)
		bystander := startTarget(t, false)
		if err := g.start(&server.Process{Cmd: target}); err != nil {
			t.Fatal(err)
		}
		if g.preStart() != nil {
			t.Fatal("a cool card must pass the start check")
		}
		c.set(t, "temp2_input", 91000)
		if !waitGone(target.Process.Pid) {
			t.Fatal("backend not stopped")
		}
		if !alive(bystander.Process.Pid) {
			t.Fatal("a process the watchdog does not own was stopped")
		}
		c.set(t, "temp2_input", 40000)
		var err error
		for i := 0; i < 100; i++ {
			if err = g.preStart(); err != nil {
				break
			}
			time.Sleep(50 * time.Millisecond)
		}
		if err == nil || !strings.Contains(err.Error(), "junction 91 C >= stop 90 C") {
			t.Fatalf("a start after a trip must be refused with the reason: %v", err)
		}
	})

	t.Run("watchdog dies", func(t *testing.T) {
		root := t.TempDir()
		newFakeCard(t, root, wdCardA, 110)
		var stopped []int
		g := newGuard(root, &stopped)
		target := startTarget(t, false)
		if err := g.start(&server.Process{Cmd: target}); err != nil {
			t.Fatal(err)
		}
		g.mu.Lock()
		wd := g.watchdogPID
		g.mu.Unlock()
		if wd <= 0 || !alive(wd) {
			t.Fatal("no watchdog process")
		}
		_ = syscall.Kill(wd, syscall.SIGKILL)
		if !waitGone(target.Process.Pid) {
			t.Fatal("backend survived its watchdog")
		}
		if got := stoppedPIDs(&stopped); len(got) != 1 || got[0] != target.Process.Pid {
			t.Fatalf("stopped %v, want only %d", got, target.Process.Pid)
		}
		if err := g.preStart(); err == nil || !strings.Contains(err.Error(), "no further backend starts") {
			t.Fatalf("a start after the watchdog died must be refused: %v", err)
		}
	})

	t.Run("cannot arm", func(t *testing.T) {
		root := t.TempDir() // no card at all
		var stopped []int
		g := newGuard(root, &stopped)
		target := startTarget(t, false)
		err := g.start(&server.Process{Cmd: target})
		if err == nil || !strings.Contains(err.Error(), "did not arm") {
			t.Fatalf("start: %v", err)
		}
		if !waitGone(target.Process.Pid) {
			t.Fatal("the watchdog that could not arm must still stop the backend")
		}
	})
}

// The thermal start check is a host check: the dry run shows it and the
// launch refuses on it; with the keys off it reads nothing.
func TestMixedHostChecksTemperature(t *testing.T) {
	root := t.TempDir()
	c := newFakeCard(t, root, wdCardA, 110)
	h := mixedHostChecks{Root: root, BusyMiB: 512, MaxCapW: 100, Thermal: mixedThermalLimits{JunctionStopC: 90, MemStopC: 80}}
	if err := h.run([]string{c.pci}); err != nil {
		t.Fatalf("cool card refused: %v", err)
	}
	c.set(t, "temp2_input", 95000)
	if err := h.run([]string{c.pci}); err == nil || !strings.Contains(err.Error(), "junction 95 C >= stop 90 C") || !strings.Contains(err.Error(), "MIXED_JUNCTION_STOP_C") {
		t.Fatalf("hot card: %v", err)
	}
	h.Thermal = mixedThermalLimits{}
	if err := h.run([]string{c.pci}); err != nil {
		t.Fatalf("thermal keys off must not refuse: %v", err)
	}
}

// F8: the started pid is a wrapper that runs the server as a setsid child
// (as ggrun-scope-watch does). The watchdog finds the server, keeps watching
// it after the wrapper is SIGKILLed, and stops it on a trip.
func TestWatchdogStopsTheServerBehindAKilledWrapper(t *testing.T) {
	root := t.TempDir()
	card := newFakeCard(t, root, wdCardB, 100)
	wrapper := exec.Command("sh", "-c", "setsid sleep 60 & wait")
	if err := wrapper.Start(); err != nil {
		t.Fatal(err)
	}
	wdone := make(chan struct{})
	go func() { _ = wrapper.Wait(); close(wdone) }()
	t.Cleanup(func() { _ = wrapper.Process.Kill(); <-wdone })
	time.Sleep(200 * time.Millisecond)
	code, log := runWatchdogAsync(t, root, wrapper.Process.Pid, []string{card.pci}, filepath.Join(t.TempDir(), "trip"))
	srv := 0
	for i := 0; i < 100 && srv == 0; i++ {
		if _, after, ok := strings.Cut(log.String(), "server pid "); ok {
			fmt.Sscanf(after, "%d", &srv)
		}
		time.Sleep(20 * time.Millisecond)
	}
	if srv == 0 || srv == wrapper.Process.Pid || !strings.HasSuffix(procExe(srv), "sleep") {
		t.Fatalf("server not resolved behind the wrapper: %d\n%s", srv, log.String())
	}
	t.Cleanup(func() { _ = syscall.Kill(srv, syscall.SIGKILL) })
	_ = wrapper.Process.Signal(syscall.SIGKILL)
	<-wdone
	select {
	case c := <-code:
		t.Fatalf("watchdog ended (%d) with the server still running\n%s", c, log.String())
	case <-time.After(300 * time.Millisecond):
	}
	if !strings.Contains(log.String(), "still watching server pid") {
		t.Fatalf("log: %s", log.String())
	}
	card.set(t, "temp2_input", 85000)
	select {
	case c := <-code:
		if c != wdExitTemp {
			t.Fatalf("exit %d\n%s", c, log.String())
		}
	case <-time.After(5 * time.Second):
		t.Fatalf("no trip\n%s", log.String())
	}
	if procStartTime(srv) != "" {
		t.Fatalf("server pid %d still running after the trip\n%s", srv, log.String())
	}
}

// F9: under ggrun's real ggrun-scope-watch script the server is the setsid
// session leader, not the watcher subshell's sleep, even while the server is
// still a shell for half a second before it execs. After the wrapper is
// SIGKILLed the watchdog keeps watching that server and stops it on a trip.
func TestWatchdogFindsTheServerUnderTheRealScopeScript(t *testing.T) {
	// The stand-in server is this test binary under another name (TestMain
	// idles on testIdleServerArg), so /proc/<pid>/exe names the stand-in.
	self, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	fake := filepath.Join(t.TempDir(), "fake-llama-server")
	if err := os.Link(self, fake); err != nil {
		data, rerr := os.ReadFile(self)
		if rerr != nil {
			t.Fatal(rerr)
		}
		if err := os.WriteFile(fake, data, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	root := t.TempDir()
	card := newFakeCard(t, root, wdCardB, 100)
	wrapper := exec.Command("/bin/sh", "-c", server.ScopeWatchScript(), "ggrun-scope-watch", strconv.Itoa(os.Getpid()),
		"/bin/sh", "-c", "sleep 0.5; exec "+fake+" "+testIdleServerArg)
	if err := wrapper.Start(); err != nil {
		t.Fatal(err)
	}
	wdone := make(chan struct{})
	go func() { _ = wrapper.Wait(); close(wdone) }()
	t.Cleanup(func() { _ = wrapper.Process.Kill(); <-wdone })
	time.Sleep(50 * time.Millisecond)
	code, log := runWatchdogAsync(t, root, wrapper.Process.Pid, []string{card.pci}, filepath.Join(t.TempDir(), "trip"))
	srv := 0
	for i := 0; i < 150 && srv == 0; i++ {
		if _, after, ok := strings.Cut(log.String(), "server pid "); ok {
			fmt.Sscanf(after, "%d", &srv)
		}
		time.Sleep(20 * time.Millisecond)
	}
	if srv == 0 || procExe(srv) != fake {
		t.Fatalf("server resolved to pid %d (%s), want %s\n%s", srv, procExe(srv), fake, log.String())
	}
	t.Cleanup(func() { _ = syscall.Kill(srv, syscall.SIGKILL) })
	_ = wrapper.Process.Signal(syscall.SIGKILL)
	<-wdone
	select {
	case c := <-code:
		t.Fatalf("watchdog ended (%d) with the server still running\n%s", c, log.String())
	case <-time.After(300 * time.Millisecond):
	}
	card.set(t, "temp2_input", 85000)
	select {
	case c := <-code:
		if c != wdExitTemp {
			t.Fatalf("exit %d\n%s", c, log.String())
		}
	case <-time.After(5 * time.Second):
		t.Fatalf("no trip\n%s", log.String())
	}
	if procStartTime(srv) != "" {
		t.Fatalf("server pid %d still running after the trip\n%s", srv, log.String())
	}
}

func devDisplay(address, vendor string) detect.PCIDisplay {
	return detect.PCIDisplay{Address: address, Vendor: vendor}
}
