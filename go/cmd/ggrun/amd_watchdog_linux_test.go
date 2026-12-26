//go:build linux

package main

import (
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/daemon"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/server"
)

// Neutral card addresses and limits; nothing here is a real host.
const (
	wdCardA = "0000:0d:00.0"
	wdCardB = "0000:0e:00.0"
)

var wdLimits = amdLimits{JunctionStopC: 90, JunctionCritMarginC: 15, MemStopC: 80, MaxCapW: 100}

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
// critical junction temperature and a critical memory temperature of 95 C.
func newFakeCard(t *testing.T, root, pci string, critJ int) fakeCard {
	t.Helper()
	c := fakeCard{root, pci}
	c.set(t, "temp1_input", 40000)
	c.set(t, "temp2_input", 45000)
	c.set(t, "temp3_input", 42000)
	c.set(t, "temp2_crit", critJ*1000)
	c.set(t, "temp3_crit", 95000)
	c.set(t, "power1_cap", 90000000)
	writeSysfs(t, filepath.Join(root, "sys", "bus", "pci", "devices", pci), "mem_info_vram_used", strconv.Itoa(10<<20))
	return c
}

// Default stops are 10 C below the junction critical value and the memory
// critical value; a configured junction value replaces the margin.
func TestAMDCardLimits(t *testing.T) {
	root := t.TempDir()
	newFakeCard(t, root, wdCardA, 110)
	newFakeCard(t, root, wdCardB, 100)
	for _, tc := range []struct {
		name     string
		limits   amdLimits
		junction [2]int // cards A and B
		mem      int
	}{
		{"defaults", amdLimits{}, [2]int{100, 90}, 95},
		{"a set stop replaces the default margin", amdLimits{JunctionStopC: 105}, [2]int{105, 100}, 95},
		{"a memory stop keeps the default margin", amdLimits{MemStopC: 80}, [2]int{100, 90}, 80},
		{"lower values win", amdLimits{JunctionStopC: 90, MemStopC: 80}, [2]int{90, 90}, 80},
		{"between the two critical values", amdLimits{JunctionStopC: 105}, [2]int{105, 100}, 95},
		{"higher values never raise a stop", amdLimits{JunctionStopC: 150, MemStopC: 150}, [2]int{110, 100}, 95},
		{"margin", amdLimits{JunctionCritMarginC: 10}, [2]int{100, 90}, 95},
		{"a smaller margin than the default wins", amdLimits{JunctionCritMarginC: 3}, [2]int{107, 97}, 95},
		{"a margin set to 0 stops at critical", amdLimits{MarginZero: true}, [2]int{110, 100}, 95},
		{"margin and ceiling, the lower wins", wdLimits, [2]int{90, 85}, 80},
	} {
		for i, pci := range []string{wdCardA, wdCardB} {
			c, err := amdCardLimits(root, pci, tc.limits)
			if err != nil || c.StopJ != tc.junction[i] || c.StopM != tc.mem || c.CapW != tc.limits.MaxCapW {
				t.Errorf("%s, card %s: %+v %v", tc.name, pci, c, err)
			}
		}
	}
	// A stop set above the critical value does not count, and the launch says so.
	high, err := amdCardLimits(root, wdCardA, amdLimits{JunctionStopC: 150, MemStopC: 80})
	if want := wdCardA + ": stop at junction 110 C (critical 110 C; a stop is never higher, so the 150 C that are set do not count), memory 80 C (critical 95 C)"; err != nil || high.describe() != want {
		t.Errorf("described as %q, %v, want %q", high.describe(), err, want)
	}
	// A margin that leaves no stop is refused, not read as "no stop".
	if _, err := amdCardLimits(root, wdCardB, amdLimits{JunctionCritMarginC: 100}); err == nil || !strings.Contains(err.Error(), "AMD_JUNCTION_CRIT_MARGIN_C") {
		t.Errorf("margin as large as the critical value: %v", err)
	}
	if _, err := amdCardLimits(root, "0000:7f:00.0", amdLimits{}); err == nil || !strings.Contains(err.Error(), "0000:7f:00.0") {
		t.Errorf("a missing card: %v", err)
	}
}

// A temperature or critical value that cannot be read refuses the start and
// names the card and the file, whatever the config says.
func TestAMDUnreadableCardIsRefused(t *testing.T) {
	for _, file := range []string{"temp2_input", "temp3_input", "temp2_crit", "temp3_crit"} {
		root := t.TempDir()
		newFakeCard(t, root, wdCardA, 110)
		c := newFakeCard(t, root, wdCardB, 100)
		path := filepath.Join(c.hwmon(), file)
		if err := os.Remove(path); err != nil {
			t.Fatal(err)
		}
		for _, limits := range []amdLimits{{}, wdLimits} {
			err := amdHostChecks{Root: root, Limits: limits}.startCheck([]string{wdCardA, wdCardB})
			if err == nil || !strings.Contains(err.Error(), wdCardB) || !strings.Contains(err.Error(), path) {
				t.Errorf("%s missing: %v", file, err)
			}
		}
		for _, value := range []int{0, -5000} {
			c.set(t, file, value)
			if _, err := amdCheckCards(root, []string{wdCardB}, amdLimits{}); err == nil || !strings.Contains(err.Error(), path) {
				t.Errorf("%s = %d: %v", file, value, err)
			}
		}
	}
}

func TestAMDCheckCards(t *testing.T) {
	root := t.TempDir()
	c := newFakeCard(t, root, wdCardA, 110)
	if _, err := amdCheckCards(root, []string{c.pci}, wdLimits); err != nil {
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
		if _, err := amdCheckCards(root, []string{c.pci}, wdLimits); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s=%d: %v, want %q", tc.file, tc.value, err, tc.want)
		}
	}
	// The cap is read only when one is configured.
	c = newFakeCard(t, root, wdCardA, 110)
	if err := os.Remove(filepath.Join(c.hwmon(), "power1_cap")); err != nil {
		t.Fatal(err)
	}
	if _, err := amdCheckCards(root, []string{c.pci}, amdLimits{}); err != nil {
		t.Fatalf("no cap configured: %v", err)
	}
	if _, err := amdCheckCards(root, []string{c.pci}, wdLimits); err == nil || !strings.Contains(err.Error(), "power1_cap unreadable") {
		t.Fatalf("cap configured and unreadable: %v", err)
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
	if !strings.Contains(log.String(), "watching "+wdCardA+": stop at junction 90 C (critical 110 C), memory 80 C (critical 95 C), power cap above 100 W") {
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
func TestAMDTripFiles(t *testing.T) {
	dir := t.TempDir()
	own := amdTripFile(dir, os.Getpid(), procStartTime(os.Getpid()))
	reused := amdTripFile(dir, os.Getpid(), "1")
	other := filepath.Join(dir, "amd-trip-12")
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

// resetStartHooks clears the server's start hooks for one test.
func resetStartHooks(t *testing.T) {
	t.Helper()
	oldPre, oldGuard, oldLaunch, oldHIP := server.PreStartCheck, server.StartGuard, launchAMDGuard, server.HIPLaunch
	t.Cleanup(func() {
		server.PreStartCheck, server.StartGuard, launchAMDGuard, server.HIPLaunch = oldPre, oldGuard, oldLaunch, oldHIP
	})
	server.PreStartCheck, server.StartGuard, launchAMDGuard = nil, nil, nil
}

func captureStderr(t *testing.T, f func()) string {
	t.Helper()
	stop := captureStderrForPureEnv(t)
	f()
	return stop()
}

func amdRequest(pcis ...string) *launchRequest {
	sel := &vendorSelection{}
	for _, pci := range pcis {
		sel.Devices = append(sel.Devices, vendorDevice{Display: devDisplay(pci, "amd")})
	}
	return &launchRequest{vendorSelection: sel}
}

// A launch without an AMD card, NVIDIA-only ones first, gets no start hook
// and reads and prints nothing.
func TestAMDGuardLeavesOtherLaunchesAlone(t *testing.T) {
	resetStartHooks(t)
	host := amdHostChecks{Root: filepath.Join(t.TempDir(), "unread"), FanService: "case-fans",
		FanActive: func(string) (bool, error) { t.Error("fan service checked"); return false, nil }}
	nvidia := synthTwoNVIDIA()
	for name, c := range map[string]struct {
		req  *launchRequest
		caps *detect.Capabilities
		be   *backendInfo
	}{
		"NVIDIA, every card":   {&launchRequest{}, nvidia, nil},
		"NVIDIA, numeric":      {&launchRequest{GPUsFlag: "0"}, nvidia, nil},
		"no GPU":               {&launchRequest{}, &detect.Capabilities{}, nil},
		"CPU run, GPUs hidden": {&launchRequest{CPUMode: true}, vulkaninfoMI50Caps(2), &backendInfo{Tag: "llama"}},
	} {
		var err error
		out := captureStderr(t, func() { err = installAMDGuard(c.req, c.caps, c.be, host, t.TempDir()) })
		if err != nil || out != "" {
			t.Errorf("%s: %v, printed %q", name, err, out)
		}
		if server.PreStartCheck != nil || server.StartGuard != nil {
			t.Fatalf("%s: start hooks set", name)
		}
		if lines, err := host.dryRun(c.req, c.caps, c.be); err != nil || len(lines) != 0 {
			t.Errorf("%s, dry run: %q %v", name, lines, err)
		}
	}
	if code := amdWatchdogMain([]string{"--pid", strconv.Itoa(os.Getpid())}); code != wdExitRefused {
		t.Fatalf("a watchdog with no card must refuse to run: exit %d", code)
	}
}

// Every selection by address is guarded with no config key set, and refused
// when a card cannot be watched, is hot, or is in use.
func TestAMDGuardIsOnByDefault(t *testing.T) {
	resetStartHooks(t)
	root := t.TempDir()
	newFakeCard(t, root, wdCardA, 110)
	b := newFakeCard(t, root, wdCardB, 100)
	host := amdHostChecks{Root: root, BusyMiB: amdBusyMiB}
	req := amdRequest(wdCardA, wdCardB)
	install := func() (string, error) {
		t.Helper()
		server.PreStartCheck, server.StartGuard = nil, nil
		var err error
		out := captureStderr(t, func() { err = installAMDGuard(req, nil, nil, host, t.TempDir()) })
		if hooked := server.PreStartCheck != nil && server.StartGuard != nil; hooked != (err == nil) {
			t.Fatalf("hooks %v with error %v", hooked, err)
		}
		return out, err
	}
	out, err := install()
	if err != nil || !strings.Contains(out, wdCardA+": stop at junction 100 C") || !strings.Contains(out, wdCardB+": stop at junction 90 C") {
		t.Fatalf("%v\n%s", err, out)
	}
	lines, err := host.dryRun(req, nil, nil)
	if err != nil || len(lines) != 1 || !strings.Contains(lines[0], wdCardB+": stop at junction 90 C (critical 100 C), memory 95 C (critical 95 C)") {
		t.Fatalf("dry run: %q %v", lines, err)
	}
	// The state now refuses the launch and is reported by the dry run.
	dir := filepath.Dir(filepath.Dir(b.hwmon()))
	for _, tc := range []struct {
		do, undo func()
		want     string
	}{
		{func() { b.set(t, "temp2_input", 100000) }, func() { b.set(t, "temp2_input", 45000) }, "junction 100 C >= stop 90 C"},
		{func() { writeSysfs(t, dir, "mem_info_vram_used", strconv.Itoa(9000<<20)) },
			func() { writeSysfs(t, dir, "mem_info_vram_used", "0") }, wdCardB + " already has 9000 MiB in use"},
	} {
		tc.do()
		if _, err := install(); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("launch: %v, want %q", err, tc.want)
		}
		lines, err := host.dryRun(req, nil, nil)
		if err != nil || len(lines) != 2 || !strings.Contains(lines[1], "a launch now would be refused") || !strings.Contains(lines[1], tc.want) {
			t.Errorf("dry run: %q %v, want %q", lines, err, tc.want)
		}
		tc.undo()
	}
	// A card that cannot be watched refuses both.
	if err := os.Remove(filepath.Join(b.hwmon(), "temp2_crit")); err != nil {
		t.Fatal(err)
	}
	if _, err := install(); err == nil || !strings.Contains(err.Error(), "temp2_crit unreadable") {
		t.Errorf("launch without temp2_crit: %v", err)
	}
	if _, err := host.dryRun(req, nil, nil); err == nil || !strings.Contains(err.Error(), "temp2_crit unreadable") {
		t.Errorf("dry run without temp2_crit: %v", err)
	}
}

// GPUs detection knows by name only (vulkaninfo): watched when the launch
// uses all of them and the inventory has as many, never refused because they
// cannot be read, and never refused for being in use.
func TestAMDGuardWithoutSelection(t *testing.T) {
	newHost := func(n int, readable ...int) (amdHostChecks, []string) {
		root := fakeMI50Sysfs(t, n, false)
		for _, k := range readable {
			newFakeCard(t, root, mi50Address(k), 100)
			writeSysfs(t, filepath.Join(root, "sys", "bus", "pci", "devices", mi50Address(k)), "mem_info_vram_used", strconv.Itoa(3000<<20))
		}
		return amdHostChecks{Root: root, BusyMiB: amdBusyMiB}, []string{mi50Address(0), mi50Address(1)}
	}
	both, addresses := newHost(2, 0, 1)
	one, _ := newHost(2, 1)
	none, _ := newHost(1)
	three, _ := newHost(3, 0, 1, 2)
	for _, tc := range []struct {
		name  string
		host  amdHostChecks
		gpus  string
		n     int
		cards []string
		note  string
	}{
		{"every card", both, "", 2, addresses, ""},
		{"every card by number", both, "0,1", 2, addresses, ""},
		{"one of two by number", both, "1", 2, nil, "PCI addresses are not known"},
		{"fewer detected than in the inventory", three, "", 2, nil, "PCI addresses are not known"},
		{"one card without sensors", one, "", 2, addresses[1:], "no temperature stop runs for " + addresses[0]},
		{"an APU", none, "", 1, nil, "no temperature stop runs for " + addresses[0]},
	} {
		t.Run(tc.name, func(t *testing.T) {
			resetStartHooks(t)
			req, caps := &launchRequest{GPUsFlag: tc.gpus}, vulkaninfoMI50Caps(tc.n)
			w := tc.host.watch(req, caps, nil)
			if strings.Join(w.Cards, ",") != strings.Join(tc.cards, ",") || w.Selected || (w.Note == "") != (tc.note == "") || !strings.Contains(w.Note, tc.note) {
				t.Fatalf("%+v", w)
			}
			var err error
			out := captureStderr(t, func() { err = installAMDGuard(req, caps, nil, tc.host, t.TempDir()) })
			if err != nil || !strings.Contains(out, tc.note) || strings.Contains(out, "stop at junction 90 C") != (len(tc.cards) > 0) {
				t.Fatalf("%v\n%s", err, out)
			}
			if (server.PreStartCheck != nil) != (len(tc.cards) > 0) {
				t.Fatal("start hooks do not match the watched cards")
			}
			lines, err := tc.host.dryRun(req, caps, nil)
			if err != nil || !strings.Contains(strings.Join(lines, "\n"), tc.note) {
				t.Fatalf("dry run: %q %v", lines, err)
			}
		})
	}
}

// The whole path of a launch: a healthy server is stopped on a trip and no
// further start runs in this launch, also after the card has cooled down.
func TestAMDTripStopsTheServerAndNoRestartFollows(t *testing.T) {
	resetStartHooks(t)
	root := t.TempDir()
	card := newFakeCard(t, root, wdCardA, 110)
	if err := installAMDGuard(amdRequest(wdCardA), nil, nil, amdHostChecks{Root: root, BusyMiB: amdBusyMiB}, t.TempDir()); err != nil {
		t.Fatal(err)
	}
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	start := func() (*server.Process, error) {
		l, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		port := l.Addr().(*net.TCPAddr).Port
		_ = l.Close()
		return server.StartWithTimeoutTo([]string{exe, testHealthServerArg, "--port", strconv.Itoa(port)}, port, 30*time.Second, io.Discard, io.Discard)
	}
	p, err := start()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = p.Stop() })
	if !p.IsRunning() {
		t.Fatal("the server does not run")
	}
	card.set(t, "temp2_input", 111000)
	for i := 0; i < 300 && p.IsRunning(); i++ {
		time.Sleep(50 * time.Millisecond)
	}
	if p.IsRunning() {
		t.Fatal("the server still runs at 111 C")
	}
	card.set(t, "temp2_input", 40000)
	again, err := start()
	if again != nil || err == nil || !strings.Contains(err.Error(), "junction 111 C >= stop 100 C") {
		t.Fatalf("a restart after a trip: %v %v", again, err)
	}
}

// The inputs of a launch install the stop with the config's checks, and an AMD
// card it cannot watch ends the launch before it plans. The address is no card
// on any host.
func TestLaunchPlanInputsInstallTheAMDStop(t *testing.T) {
	resetStartHooks(t)
	cfg := config.Defaults()
	cfg.CacheDir = t.TempDir()
	in := launchPlanInputs(amdRequest("ffff:ff:1f.7"), cfg, nil, "")
	if in.Prepare == nil {
		t.Fatal("a launch plans without prepareLaunchDevices")
	}
	err := in.Prepare(nil, nil, nil)
	if err == nil || !strings.Contains(err.Error(), "no temperature stop can protect the card") {
		t.Fatalf("a selected AMD card without sensors: %v", err)
	}
	// The checks are the config's: a fan service that no host has.
	cfg.AMDFanService = "ggrun-test-no-such-fan-service"
	if err := in.Prepare(nil, nil, nil); err == nil || !strings.Contains(err.Error(), "AMD_FAN_SERVICE") {
		t.Fatalf("the configured fan service was not checked: %v", err)
	}
}

// The dry run prints the stop values it would use and exits 1 for a card a
// launch could not watch.
func TestPlanLaunchAMDTemperatureStop(t *testing.T) {
	launchOrderTestEnv(t)
	c := launchOrderCase{goldenPlanCase: goldenPlanCase{name: "amd2/dense-large/temperature-stop", hw: "mixed3", model: "dense-large"}}
	launchOrderRunCase(t, c, func(t *testing.T) {
		selectorsOn(t)
		root := fakeMI50Sysfs(t, 2, false, 0, 0)
		newFakeCard(t, root, mi50Address(0), 100)
		second := newFakeCard(t, root, mi50Address(1), 110)
		loader := mi50Loader(2, false)
		run := func() (*launchPlan, *planError, string) {
			req, m := planLaunchFixture(t, c.hw, c.model, "--gpus", "amd:0,amd:1")
			host, err := planLaunchSilentInventory(req.InventoryPath)
			if err != nil {
				t.Fatal(err)
			}
			req.InventoryPath, host.GPUs = "", vulkaninfoMI50Caps(2).GPUs
			be := goldenPlanBackend(t, "")
			be.Dialect = "vulkan"
			in := goldenPlanInputs(t, c.name, m, be, nil)
			in.Detect = func() (*detect.Capabilities, error) { return host, nil }
			in.HostDisplays = sysfsDisplays(t, root, nil)
			in.ListVulkan = func(string) ([]listedDevice, error) { return loader.defaultListing(), nil }
			in.ListVulkanUnder = func(_, visible string) (string, error) { return loader.output(visible, true), nil }
			in.AMDHost = func(*config.Config) amdHostChecks { return amdHostChecks{Root: root, BusyMiB: amdBusyMiB} }
			notes := planLaunchCollect(&in)
			plan, planErr := planLaunch(req, in)
			var text strings.Builder
			for _, n := range *notes {
				text.WriteString(n.Text)
			}
			return plan, planErr, text.String()
		}
		plan, planErr, text := run()
		if planErr != nil || plan == nil || !strings.Contains(text, "[dry-run] AMD temperature stop: ") ||
			!strings.Contains(text, mi50Address(0)+": stop at junction 90 C") || !strings.Contains(text, mi50Address(1)+": stop at junction 100 C") {
			t.Fatalf("%+v\n%s", planErr, text)
		}
		if err := os.Remove(filepath.Join(second.hwmon(), "temp2_input")); err != nil {
			t.Fatal(err)
		}
		if plan, planErr, _ = run(); plan != nil || planErr == nil || planErr.Code != 1 || !strings.Contains(planErr.Message, mi50Address(1)+" temp2_input unreadable") {
			t.Fatalf("an unreadable card: %+v %+v", plan, planErr)
		}
	})
}

// Before a restart the card is read again, not remembered.
func TestAMDRestartIsRefusedWhenACardBecomesUnreadable(t *testing.T) {
	resetStartHooks(t)
	root := t.TempDir()
	card := newFakeCard(t, root, wdCardA, 110)
	fans := true
	host := amdHostChecks{Root: root, BusyMiB: amdBusyMiB, FanService: "case-fans", FanActive: func(string) (bool, error) { return fans, nil }}
	if err := installAMDGuard(amdRequest(wdCardA), nil, nil, host, t.TempDir()); err != nil {
		t.Fatal(err)
	}
	if err := server.PreStartCheck(); err != nil {
		t.Fatal(err)
	}
	fans = false
	if err := server.PreStartCheck(); err == nil || !strings.Contains(err.Error(), "AMD_FAN_SERVICE") {
		t.Fatalf("stopped fans: %v", err)
	}
	fans = true
	if err := os.Remove(filepath.Join(card.hwmon(), "temp2_input")); err != nil {
		t.Fatal(err)
	}
	if err := server.PreStartCheck(); err == nil || !strings.Contains(err.Error(), "temp2_input unreadable") {
		t.Fatalf("unreadable card: %v", err)
	}
}

// The real process path: ggrun's guard starts this test binary as the
// watchdog (TestMain dispatches __amd-watchdog), waits for it to arm, and
// stops the backend when the watchdog trips or dies.
func TestAMDGuardProcess(t *testing.T) {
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
	newGuard := func(root string, stopped *[]int) *amdGuard {
		dir := t.TempDir()
		return &amdGuard{cards: []string{wdCardA}, host: amdHostChecks{Root: root, Limits: wdLimits}, exe: exe, logDir: dir, armWait: 10 * time.Second,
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
		if why, unreadable := g.stopReason(); why == "" || unreadable || g.lift() == nil {
			t.Fatalf("not final: %q, unreadable %v", why, unreadable)
		}
	})

	t.Run("does not end", func(t *testing.T) {
		var stopped []int
		g := newGuard(t.TempDir(), &stopped)
		g.exe = filepath.Join(t.TempDir(), "watchdog")
		if err := os.WriteFile(g.exe, []byte("#!/bin/sh\necho armed\nkill -9 \"$3\"\nexec sleep 60\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		target := startTarget(t, false)
		if err := g.start(&server.Process{Cmd: target}); err != nil {
			t.Fatal(err)
		}
		defer syscall.Kill(g.watchdogPID, syscall.SIGKILL)
		if !waitGone(target.Process.Pid) {
			t.Fatal("backend not stopped")
		}
		g.armWait = 100 * time.Millisecond
		if why, unreadable := g.stopReason(); !strings.Contains(why, "did not end within") || unreadable || g.lift() == nil {
			t.Fatalf("not final: %q, unreadable %v", why, unreadable)
		}
	})
}

// The launch's checks of an AMD card, each with its fix, and their config.
func TestAMDHostChecks(t *testing.T) {
	root := t.TempDir()
	c := newFakeCard(t, root, wdCardA, 110)
	h := amdHostChecksFromConfig(&config.Config{AMDFanService: "case-fans", AMDPowerCapW: 150, AMDJunctionStopC: 90,
		AMDJunctionCritMarginC: 12, AMDMemStopC: 80})
	if h.Root != "/" || h.FanService != "case-fans" || h.BusyMiB != amdBusyMiB || h.Limits != (amdLimits{JunctionStopC: 90, JunctionCritMarginC: 12, MemStopC: 80, MaxCapW: 150}) {
		t.Fatalf("from config: %+v", h)
	}
	if got := amdHostChecksFromConfig(&config.Config{AMDJunctionCritMarginZero: true}).Limits; got != (amdLimits{MarginZero: true}) {
		t.Fatalf("a margin of 0 from config: %+v", got)
	}
	fans := true
	h.Root, h.FanActive = root, func(string) (bool, error) { return fans, nil }
	w := amdWatch{Cards: []string{c.pci}, Selected: true}
	if err := h.startCheck(w.Cards); err != nil {
		t.Fatalf("all fine refused: %v", err)
	}
	fans = false
	if err := h.startCheck(w.Cards); err == nil || !strings.Contains(err.Error(), "sudo systemctl start case-fans") {
		t.Errorf("fans: %v", err)
	}
	fans = true
	c.set(t, "power1_cap", 250000000)
	if err := h.startCheck(w.Cards); err == nil || !strings.Contains(err.Error(), "echo 150000000 | sudo tee "+c.hwmon()+"/power1_cap") {
		t.Errorf("cap: %v", err)
	}
	c.set(t, "power1_cap", 150000000)
	if err := h.busyCheck(w); err != nil {
		t.Errorf("idle card: %v", err)
	}
	writeSysfs(t, filepath.Join(root, "sys", "bus", "pci", "devices", c.pci), "mem_info_vram_used", strconv.Itoa(17323<<20))
	if err := h.busyCheck(w); err == nil || !strings.Contains(err.Error(), "17323 MiB in use") || !strings.Contains(err.Error(), "select another card") {
		t.Errorf("busy card: %v", err)
	}
	if err := h.startCheck([]string{"0000:77:00.0"}); err == nil || !strings.Contains(err.Error(), "lspci -s 0000:77:00.0") {
		t.Errorf("missing card: %v", err)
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

// hang replaces a sensor by a FIFO nobody writes to: a read never returns.
func (c fakeCard) hang(t *testing.T, name string) {
	t.Helper()
	path := filepath.Join(c.hwmon(), name)
	tmp := filepath.Join(c.root, ".fifo-"+name)
	if err := syscall.Mkfifo(tmp, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Rename(tmp, path); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { // lets the blocked readers go
		if f, err := os.OpenFile(path, os.O_RDWR, 0); err == nil {
			time.Sleep(20 * time.Millisecond)
			_ = f.Close()
		}
	})
}

func (c fakeCard) setPower(t *testing.T, status string) {
	t.Helper()
	writeSysfs(t, filepath.Join(c.root, "sys", "bus", "pci", "devices", c.pci, "power"), "runtime_status", status)
}

// A driver that hangs in a sensor read ends in a stop and a refused start.
func TestAMDHungSensorRead(t *testing.T) {
	root := t.TempDir()
	c := newFakeCard(t, root, wdCardA, 110)
	target := startTarget(t, false)
	code, log := runWatchdogAsync(t, root, target.Process.Pid, []string{wdCardA}, filepath.Join(t.TempDir(), "trip"))
	c.hang(t, "temp2_input")
	if got := waitCode(t, code); got != wdExitUnreadable || alive(target.Process.Pid) || !strings.Contains(log.String(), "no answer within 3s") {
		t.Fatalf("exit %d, alive %v\n%s", got, alive(target.Process.Pid), log.String())
	}
	if err := (amdHostChecks{Root: root}).startCheck([]string{wdCardA}); err == nil || !strings.Contains(err.Error(), "no answer within 3s") {
		t.Fatalf("start check: %v", err)
	}
}

// Every value that can be read is judged, on every card: one over its limit
// decides the kind of the stop, whatever else cannot be read at that moment.
func TestAMDLimitWinsOverAnUnreadableSensor(t *testing.T) {
	gone := func(c fakeCard, name string) { _ = os.Remove(filepath.Join(c.hwmon(), name)) }
	for name, tc := range map[string]struct {
		breakIt func(t *testing.T, a, b fakeCard) // the limit first, so no reading sees only the other
		code    int
		message string
		// critical says that the start check alone can see it: a running watchdog
		// knows the critical values.
		critical bool
	}{
		"other card hot": {func(t *testing.T, a, b fakeCard) { b.set(t, "temp2_input", 120000); gone(a, "temp2_input") },
			wdExitTemp, wdCardB + " junction 120 C", false},
		"other card hot, whole card gone": {func(t *testing.T, a, b fakeCard) {
			b.set(t, "temp2_input", 120000)
			_ = os.RemoveAll(filepath.Join(a.root, "sys", "bus", "pci", "devices", a.pci))
		}, wdExitTemp, wdCardB + " junction 120 C", false},
		"other card over its cap": {func(t *testing.T, a, b fakeCard) { b.set(t, "power1_cap", 300000000); gone(a, "temp2_input") },
			wdExitCap, wdCardB + " power cap 300 W", false},
		"junction hot, memory unreadable": {func(t *testing.T, a, b fakeCard) { a.set(t, "temp2_input", 120000); gone(a, "temp3_input") },
			wdExitTemp, wdCardA + " junction 120 C", false},
		"memory hot, junction unreadable": {func(t *testing.T, a, b fakeCard) { a.set(t, "temp3_input", 120000); gone(a, "temp2_input") },
			wdExitTemp, wdCardA + " memory 120 C", false},
		"cap raised, junction unreadable": {func(t *testing.T, a, b fakeCard) { a.set(t, "power1_cap", 300000000); gone(a, "temp2_input") },
			wdExitCap, wdCardA + " power cap 300 W", false},
		"other card hot, sensor hangs": {func(t *testing.T, a, b fakeCard) { b.set(t, "temp2_input", 120000); a.hang(t, "temp2_input") },
			wdExitTemp, wdCardB + " junction 120 C", false},
		"memory hot, junction hangs": {func(t *testing.T, a, b fakeCard) { a.set(t, "temp3_input", 120000); a.hang(t, "temp2_input") },
			wdExitTemp, wdCardA + " memory 120 C", false},
		"memory hot, critical junction unreadable": {func(t *testing.T, a, b fakeCard) { a.set(t, "temp3_input", 120000); gone(a, "temp2_crit") },
			wdExitTemp, wdCardA + " memory 120 C", true},
		"junction over the configured stop, critical unreadable": {func(t *testing.T, a, b fakeCard) { a.set(t, "temp2_input", 90000); gone(a, "temp2_crit") },
			wdExitTemp, wdCardA + " junction 90 C >= stop 90 C", true},
	} {
		t.Run(name, func(t *testing.T) {
			root := t.TempDir()
			cards := []string{wdCardA, wdCardB}
			a, b := newFakeCard(t, root, wdCardA, 110), newFakeCard(t, root, wdCardB, 110)
			if tc.critical {
				tc.breakIt(t, a, b)
			} else {
				target := startTarget(t, false)
				trip, log, armed, code := filepath.Join(t.TempDir(), "trip"), &syncBuilder{}, make(chan struct{}), make(chan int, 1)
				// A long interval: both changes fall between two readings.
				go func() {
					code <- runWatchdog(watchdogConfig{PID: target.Process.Pid, Cards: cards, Root: root, Limits: wdLimits, Interval: time.Second,
						Grace: 300 * time.Millisecond, Log: log, TripFile: trip, Armed: func() { close(armed) }})
				}()
				<-armed
				time.Sleep(200 * time.Millisecond)
				begin := time.Now()
				tc.breakIt(t, a, b)
				got := waitCode(t, code)
				data, _ := os.ReadFile(trip)
				if kind, why := parseAMDTrip(string(data)); got != tc.code || kind != tc.code || !strings.Contains(why, tc.message) {
					t.Errorf("exit %d, want %d, trip file %q\n%s", got, tc.code, data, log.String())
				}
				if took := time.Since(begin); took >= amdReadTimeout {
					t.Errorf("the stop took %s: it waited for a sensor that does not answer", took)
				}
			}
			begin := time.Now()
			_, err := amdCheckCards(root, cards, wdLimits)
			if err == nil || sensorUnreadable(err) || !strings.Contains(err.Error(), tc.message) {
				t.Errorf("start check: %v", err)
			}
			if took := time.Since(begin); took >= amdReadTimeout {
				t.Errorf("the start check took %s", took)
			}
			// The dry run and the launch still see that the card cannot be watched.
			if _, err := amdReadCards(root, cards, wdLimits); !strings.Contains(name, "hang") && !sensorUnreadable(err) {
				t.Errorf("readable: %v", err)
			}
		})
	}
}

// A value over its limit is not read again because another one failed: it could
// be back below by then.
func TestAMDLimitIsNotReadAgain(t *testing.T) {
	unreadable := &amdUnreadableError{PCI: wdCardA, Path: "temp3_input", Err: os.ErrNotExist}
	for junction, want := range map[int]int{120: 1, 50: 2} {
		calls, k := 0, amdLook{card: amdCard{PCI: wdCardA, StopJ: 90}}
		_, err := amdPersist(t.TempDir(), wdCardA, func() error {
			calls++
			k.reading.Junction = junction
			return k.judge(unreadable)
		})
		if calls != want || k.err != unreadable || (k.code == wdExitTemp) != (junction == 120) || (err == nil) != (junction == 120) {
			t.Errorf("junction %d: %d reads, code %d, %v, %v", junction, calls, k.code, k.err, err)
		}
	}
}

// Cards that do not answer are waited for together, not one after the other.
func TestAMDHungCardsAreWaitedForTogether(t *testing.T) {
	root := t.TempDir()
	a, b := newFakeCard(t, root, wdCardA, 110), newFakeCard(t, root, wdCardB, 110)
	target := startTarget(t, false)
	code, log := runWatchdogAsync(t, root, target.Process.Pid, []string{wdCardA, wdCardB}, filepath.Join(t.TempDir(), "trip"))
	begin := time.Now()
	for _, name := range []string{"temp2_input", "temp3_input"} {
		a.hang(t, name)
		b.hang(t, name)
	}
	if got, took := waitCode(t, code), time.Since(begin); got != wdExitUnreadable || took >= 2*amdReadTimeout {
		t.Fatalf("exit %d after %s\n%s", got, took, log.String())
	}
}

// Recent kernels refuse sensor reads of a runtime-suspended card. That is no
// trip while the server idles; the same failure on an awake card is one.
func TestWatchdogKeepsTheServerOfASuspendedCard(t *testing.T) {
	root := t.TempDir()
	c := newFakeCard(t, root, wdCardA, 110)
	c.setPower(t, "active")
	target := startTarget(t, false)
	code, log := runWatchdogAsync(t, root, target.Process.Pid, []string{wdCardA}, filepath.Join(t.TempDir(), "trip"))
	still := func(when string) {
		t.Helper()
		select {
		case got := <-code:
			t.Fatalf("%s: stopped, exit %d\n%s", when, got, log.String())
		case <-time.After(500 * time.Millisecond):
		}
	}
	input := filepath.Join(c.hwmon(), "temp2_input")
	c.setPower(t, "suspended")
	if err := os.Remove(input); err != nil {
		t.Fatal(err)
	}
	still("suspended")
	c.setPower(t, "resuming")
	still("resuming")
	c.set(t, "temp2_input", 50000)
	c.setPower(t, "active")
	still("awake again")
	if !strings.Contains(log.String(), "suspended: true") || !strings.Contains(log.String(), "suspended: false") {
		t.Fatalf("log: %s", log.String())
	}
	if err := os.Remove(input); err != nil {
		t.Fatal(err)
	}
	if got := waitCode(t, code); got != wdExitUnreadable {
		t.Fatalf("exit %d", got)
	}
}

// The start check wakes a suspended card and refuses one that stays asleep.
func TestAMDStartCheckWakesASuspendedCard(t *testing.T) {
	open := openRenderNode
	t.Cleanup(func() { openRenderNode = open })
	root := t.TempDir()
	c := newFakeCard(t, root, wdCardA, 110)
	c.setPower(t, "suspended")
	check := func() error { return amdHostChecks{Root: root}.startCheck([]string{wdCardA}) }
	opened := 0
	openRenderNode = func(path string) (*os.File, error) {
		opened++
		if path != filepath.Join(root, "dev", "dri", "renderD128") {
			t.Errorf("opened %s", path)
		}
		return os.Open(os.DevNull)
	}
	if err := check(); err != nil || opened != 0 {
		t.Fatalf("a readable card is not woken: %v, opened %d", err, opened)
	}
	if err := os.Remove(filepath.Join(c.hwmon(), "temp2_input")); err != nil {
		t.Fatal(err)
	}
	if err := check(); err == nil || !strings.Contains(err.Error(), "no render node") {
		t.Fatalf("without a render node: %v", err)
	}
	writeSysfs(t, filepath.Join(root, "sys", "bus", "pci", "devices", wdCardA, "drm", "renderD128"), "dev", "226:128")
	if err := check(); err == nil || opened != 1 || !strings.Contains(err.Error(), "temp2_input unreadable") {
		t.Fatalf("still asleep: %v, opened %d", err, opened)
	}
	openRenderNode = func(string) (*os.File, error) {
		c.set(t, "temp2_input", 45000)
		c.setPower(t, "active")
		return os.Open(os.DevNull)
	}
	if err := check(); err != nil {
		t.Fatalf("woken: %v", err)
	}
}

// A hot card's server that ignores SIGINT and SIGTERM is killed 4 s after the
// reading, whatever grace the other stops use.
func TestWatchdogStopsAHotCardFaster(t *testing.T) {
	root := t.TempDir()
	c := newFakeCard(t, root, wdCardA, 110)
	target := startTarget(t, true)
	armed := make(chan struct{})
	code := make(chan int, 1)
	go func() {
		code <- runWatchdog(watchdogConfig{PID: target.Process.Pid, Cards: []string{wdCardA}, Root: root, Limits: wdLimits,
			Interval: 20 * time.Millisecond, Grace: amdStopGrace, Log: io.Discard, Armed: func() { close(armed) }})
	}()
	<-armed
	c.set(t, "temp2_input", 95000)
	hot := time.Now()
	got := waitCode(t, code)
	if took := time.Since(hot); got != wdExitTemp || alive(target.Process.Pid) || took < 3*time.Second || took > 6*time.Second {
		t.Fatalf("exit %d after %s, alive %v", got, took, alive(target.Process.Pid))
	}
}

// A trip whose file cannot be written still refuses the next start, also one
// that follows the backend's end at once.
func TestAMDTripWithoutATripFile(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	root := t.TempDir()
	c := newFakeCard(t, root, wdCardA, 110)
	dir := t.TempDir()
	g := &amdGuard{cards: []string{wdCardA}, host: amdHostChecks{Root: root}, exe: exe, logDir: dir, armWait: 10 * time.Second,
		tripFile: filepath.Join(dir, "missing", "trip")}
	target := startTarget(t, false)
	if err := g.start(&server.Process{Cmd: target}); err != nil {
		t.Fatal(err)
	}
	if err := g.preStart(); err != nil {
		t.Fatalf("a running backend blocks no start: %v", err)
	}
	c.set(t, "temp2_input", 111000)
	for i := 0; i < 500 && alive(target.Process.Pid); i++ {
		time.Sleep(10 * time.Millisecond)
	}
	c.set(t, "temp2_input", 45000)
	if err := g.preStart(); err == nil || !strings.Contains(err.Error(), "exited 6") {
		t.Fatalf("a start after the trip: %v", err)
	}
}

// ggrun exits with the status the systemd example does not restart on, and
// says it was the temperature stop; after a normal end it goes on.
func TestExitOnAMDStop(t *testing.T) {
	const env = "GGRUN_TEST_EXIT_ON_AMD_STOP"
	if why, child := os.LookupEnv(env); child {
		launchAMDGuard = &amdGuard{stopped: why, tripFile: filepath.Join(t.TempDir(), "none")}
		exitOnAMDStop(nil, []string{wdCardB}, func() { fmt.Fprintln(os.Stderr, "companions stopped") })
		os.Exit(0)
	}
	for why, want := range map[string]int{"card junction 111 C >= stop 110 C": amdStopExitCode, "": 0} {
		cmd := exec.Command(os.Args[0], "-test.run=^TestExitOnAMDStop$")
		cmd.Env = append(os.Environ(), env+"="+why)
		out, _ := cmd.CombinedOutput()
		if got := cmd.ProcessState.ExitCode(); got != want || strings.Contains(string(out), "not a crash: "+why) != (want != 0) || strings.Contains(string(out), "companions stopped") != (want != 0) {
			t.Errorf("reason %q: exit %d, want %d\n%s", why, got, want, out)
		}
	}
	// A card the plan leaves out is watched too; the message then has a way out.
	for card, want := range map[string]bool{wdCardA: false, wdCardB: true} {
		cmd := exec.Command(os.Args[0], "-test.run=^TestExitOnAMDStop$")
		cmd.Env = append(os.Environ(), env+"="+card+" temp2_input unreadable")
		out, _ := cmd.CombinedOutput()
		if got := strings.Contains(string(out), "launch again. "+wdCardB+" is selected but not used by this plan; leave it out with --gpus."); got != want {
			t.Errorf("%s: way out %v, want %v\n%s", card, got, want, out)
		}
	}
	unit, err := os.ReadFile(filepath.Join("..", "..", "..", "examples", "systemd", "ggrun.service"))
	if err != nil || !strings.Contains(string(unit), fmt.Sprintf("\nRestartPreventExitStatus=%d\n", amdStopExitCode)) {
		t.Errorf("examples/systemd/ggrun.service: %v", err)
	}
}

// A CPU launch on a Vulkan build still sees the GPUs, so it is watched like
// any other launch without a selection.
func TestAMDGuardOnACPULaunchOfAVulkanBuild(t *testing.T) {
	root := fakeMI50Sysfs(t, 1, false)
	newFakeCard(t, root, mi50Address(0), 100)
	host := amdHostChecks{Root: root}
	req, caps := &launchRequest{CPUMode: true}, vulkaninfoMI50Caps(1)
	if w := host.watch(req, caps, &backendInfo{Tag: "vulkan"}); len(w.Cards) != 1 || w.Selected {
		t.Errorf("Vulkan: %+v", w)
	}
	if w := host.watch(req, caps, &backendInfo{Tag: "llama"}); len(w.Cards) != 0 || w.Note != "" {
		t.Errorf("GPUs hidden: %+v", w)
	}
}

// The daemon starts its backend from its control API; after a trip /start and
// /reload stay refused.
func TestAMDTripKeepsTheDaemonFromStarting(t *testing.T) {
	resetStartHooks(t)
	root := fakeMI50Sysfs(t, 1, false)
	card := newFakeCard(t, root, mi50Address(0), 100)
	if err := installAMDGuard(&launchRequest{}, vulkaninfoMI50Caps(1), nil, amdHostChecks{Root: root}, t.TempDir()); err != nil {
		t.Fatal(err)
	}
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	freePort := func() int {
		l, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		defer l.Close()
		return l.Addr().(*net.TCPAddr).Port
	}
	port, control := freePort(), freePort()
	d := daemon.New(daemon.Config{ServerArgs: []string{exe, testHealthServerArg, "--port", strconv.Itoa(port)}, Port: port, ControlPort: control,
		ControlToken: "test", TokenFile: filepath.Join(t.TempDir(), "token"), StartupTimeoutSecs: 30})
	go func() { _ = d.Start() }()
	t.Cleanup(func() { _ = d.Close() })
	call := func(method, route string) (int, string) {
		t.Helper()
		for i := 0; ; i++ {
			req, _ := http.NewRequest(method, fmt.Sprintf("http://127.0.0.1:%d%s", control, route), strings.NewReader("{}"))
			req.Header.Set("Authorization", "Bearer test")
			resp, err := http.DefaultClient.Do(req)
			if err != nil {
				if i > 50 {
					t.Fatal(err)
				}
				time.Sleep(50 * time.Millisecond)
				continue
			}
			defer resp.Body.Close()
			body, _ := io.ReadAll(resp.Body)
			return resp.StatusCode, string(body)
		}
	}
	if status, body := call("POST", "/start"); status != http.StatusOK {
		t.Fatalf("start: %d %s", status, body)
	}
	card.set(t, "temp2_input", 101000)
	for i := 0; ; i++ {
		if _, body := call("GET", "/status"); strings.Contains(body, `"running":false`) {
			break
		}
		if i > 300 {
			t.Fatal("the daemon's server still runs at 101 C")
		}
		time.Sleep(50 * time.Millisecond)
	}
	card.set(t, "temp2_input", 40000)
	for _, route := range []string{"/start", "/reload"} {
		if status, body := call("POST", route); status != http.StatusInternalServerError || !strings.Contains(body, "junction 101 C >= stop 90 C") {
			t.Errorf("%s after a trip: %d %s", route, status, body)
		}
	}
}

// The watchdog process stops where the start check says it does: the limits
// reach it as they are, a margin of 0 included.
func TestWatchdogProcessGetsTheConfiguredJunctionStop(t *testing.T) {
	for name, limits := range map[string]amdLimits{
		"nothing set": {}, "margin 0": {MarginZero: true}, "margin 3": {JunctionCritMarginC: 3}, "stop 105": {JunctionStopC: 105},
	} {
		t.Run(name, func(t *testing.T) {
			resetStartHooks(t)
			root, logDir := t.TempDir(), t.TempDir()
			newFakeCard(t, root, wdCardA, 110)
			want, err := amdCardLimits(root, wdCardA, limits)
			if err != nil {
				t.Fatal(err)
			}
			if err := installAMDGuard(amdRequest(wdCardA), nil, nil, amdHostChecks{Root: root, BusyMiB: amdBusyMiB, Limits: limits}, logDir); err != nil {
				t.Fatal(err)
			}
			exe, err := os.Executable()
			if err != nil {
				t.Fatal(err)
			}
			l, err := net.Listen("tcp", "127.0.0.1:0")
			if err != nil {
				t.Fatal(err)
			}
			port := l.Addr().(*net.TCPAddr).Port
			_ = l.Close()
			p, err := server.StartWithTimeoutTo([]string{exe, testHealthServerArg, "--port", strconv.Itoa(port)}, port, 30*time.Second, io.Discard, io.Discard)
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = p.Stop() }()
			logs, err := filepath.Glob(filepath.Join(logDir, "amd-watchdog-*.log"))
			if err != nil || len(logs) != 1 {
				t.Fatalf("watchdog logs %v %v", logs, err)
			}
			line := fmt.Sprintf("watching %s: stop at junction %d C", wdCardA, want.StopJ)
			for deadline := time.Now().Add(5 * time.Second); ; time.Sleep(20 * time.Millisecond) {
				data, _ := os.ReadFile(logs[0])
				if strings.Contains(string(data), line) {
					return
				}
				if time.Now().After(deadline) {
					t.Fatalf("want %q in the watchdog log: %s", line, data)
				}
			}
		})
	}
}
