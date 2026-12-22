//go:build linux

package main

import (
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/server"
)

func TestAMDTripFileKind(t *testing.T) {
	for code := range amdTripKinds {
		// The reason of one kind never reads as another.
		if got, why := parseAMDTrip(amdTripText(code, "kind: unreadable, sensors unreadable")); got != code || why != "kind: unreadable, sensors unreadable" {
			t.Errorf("code %d: %d %q", code, got, why)
		}
	}
	for _, data := range []string{"", "kind: unreadable", "kind: unreadable\n", "kind: unreadable\nsensors", "kind: \nx\n", "kind: unreadable card\nx\n",
		"unreadable\nx\n", "sensors unreadable: x\n", "x\nkind: unreadable\n"} {
		if code, _ := parseAMDTrip(data); code != 0 {
			t.Errorf("%q reads as kind %d", data, code)
		}
	}
}

// Only a stop whose exit code and trip file both say "unreadable" can be
// lifted, and any later stop of another kind makes it permanent.
func TestAMDStopKindNeedsCodeAndFile(t *testing.T) {
	for name, tc := range map[string]struct {
		file   string // "" writes none
		code   int
		sensor bool
	}{
		"unreadable":              {amdTripText(wdExitUnreadable, "card x"), wdExitUnreadable, true},
		"unreadable, no file":     {"", wdExitUnreadable, true},
		"unreadable, no kind":     {"card x\n", wdExitUnreadable, false},
		"unreadable, file is hot": {amdTripText(wdExitTemp, "card x"), wdExitUnreadable, false},
		"hot":                     {amdTripText(wdExitTemp, "card x"), wdExitTemp, false},
		"hot, file is unreadable": {amdTripText(wdExitUnreadable, "card x"), wdExitTemp, false},
		"cap":                     {amdTripText(wdExitCap, "card x"), wdExitCap, false},
		"refused":                 {amdTripText(wdExitRefused, "card x"), wdExitRefused, false},
		"watchdog crashed":        {"", 1, false},
	} {
		t.Run(name, func(t *testing.T) {
			resetStartHooks(t)
			dir := t.TempDir()
			// A stand-in watchdog: __amd-watchdog --pid N --log L --trip-file F.
			script := "#!/bin/sh\necho armed\n"
			if tc.file != "" {
				script += "printf '%s' '" + tc.file + "' > \"$7\"\n"
			}
			script += "kill -9 \"$3\"\nexit " + strconv.Itoa(tc.code) + "\n"
			exe := filepath.Join(dir, "watchdog")
			if err := os.WriteFile(exe, []byte(script), 0o755); err != nil {
				t.Fatal(err)
			}
			g := &amdGuard{cards: []string{wdCardA}, host: amdHostChecks{Root: dir}, exe: exe, logDir: dir, armWait: 10 * time.Second,
				tripFile: filepath.Join(dir, "trip"), stopBackend: func(p *server.Process) { _ = p.Cmd.Process.Kill() }}
			launchAMDGuard = g
			target := startTarget(t, false)
			if err := g.start(&server.Process{Cmd: target}); err != nil {
				t.Fatal(err)
			}
			for i := 0; i < 500 && alive(target.Process.Pid); i++ {
				time.Sleep(10 * time.Millisecond)
			}
			if amdStopReason() == "" || (amdSensorStop() != "") != tc.sensor {
				t.Fatalf("stop %q, sensor stop %q", amdStopReason(), amdSensorStop())
			}
			if err := amdLiftSensorStop(); err != nil {
				t.Fatal(err)
			}
			if lifted := amdStopReason() == ""; lifted != tc.sensor {
				t.Fatalf("lifted: %v", lifted)
			}
			g.stop("sensor", true)
			g.stop("hot", false)
			g.stop("sensor", true)
			if amdSensorStop() != "" || g.lift() == nil {
				t.Fatal("a later permanent stop must stay")
			}
		})
	}
}

// amdServing runs a stand-in server under the real temperature stop with fake
// sensors, and the steps of the serving loop after it ends.
type amdServing struct {
	card     fakeCard
	p        *server.Process
	watch    *cardWatch
	limit    time.Duration
	budget   restartBudget
	said     []string
	pids     []int          // of every server that became ready
	onSay    func(line int) // called for each line said
	restarts chan int
}

func newAMDServing(t *testing.T) *amdServing {
	t.Helper()
	resetStartHooks(t)
	noDelays(t)
	root := t.TempDir()
	s := &amdServing{card: newFakeCard(t, root, wdCardA, 110), limit: 30 * time.Second, restarts: make(chan int, 10)}
	s.onBus(t, true)
	if err := installAMDGuard(amdRequest(false, wdCardA), nil, nil, amdHostChecks{Root: root, BusyMiB: amdBusyMiB}, t.TempDir()); err != nil {
		t.Fatal(err)
	}
	if err := s.start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.p.Stop() })
	// The plan does not use the card: the temperature stop alone names it.
	s.watch = servingCardWatch(root, nil, nil, 50*time.Millisecond)
	return s
}

func (s *amdServing) onBus(t *testing.T, present bool) {
	t.Helper()
	id := []byte{0x02, 0x10}
	if !present {
		id = []byte{0xff, 0xff}
	}
	if err := os.WriteFile(filepath.Join(s.card.root, "sys/bus/pci/devices", s.card.pci, "config"), id, 0o644); err != nil {
		t.Error(err)
	}
}

func (s *amdServing) start() error {
	exe, err := os.Executable()
	if err != nil {
		return err
	}
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return err
	}
	port := l.Addr().(*net.TCPAddr).Port
	_ = l.Close()
	p, err := server.StartWithTimeoutTo([]string{exe, testHealthServerArg, "--port", strconv.Itoa(port)}, port, 30*time.Second, io.Discard, io.Discard)
	if err != nil {
		return err
	}
	s.p, s.pids = p, append(s.pids, serverProcessPID(p))
	return nil
}

// serve is cmdLaunch's serving loop without a model.
func (s *amdServing) serve(stop <-chan struct{}) (int, error) {
	say := func(line string) {
		s.said = append(s.said, line)
		if s.onSay != nil {
			s.onSay(len(s.said))
		}
	}
	for {
		if !waitForShutdownCrashOrWedge(processWatch{s.p}, stop, "http://127.0.0.1:0/health", fastServingWatch) {
			return 0, nil
		}
		old := s.p
		release := func(stop <-chan struct{}) error {
			return releaseWait{watch: s.watch, gone: func() bool { return !old.IsRunning() }, startCheck: restartCheck, poll: 20 * time.Millisecond, limit: s.limit, say: say}.run(stop)
		}
		sensorStop := ""
		if err := startBlocked(s.watch, func() error { return release(stop) }, func() (err error) { sensorStop, err = restartRefusal(); return err }); err != nil {
			return recoveryExitStatus(err), err
		}
		if sensorStop == "" {
			return -1, errors.New("the stop was taken for a crash")
		}
		r := backendRecovery{budget: &s.budget, say: say, release: release, start: s.start}
		if err := r.run(stop, sensorStop); err != nil {
			if errors.Is(err, errServingStopped) {
				return 0, nil
			}
			return recoveryExitStatus(err), err
		}
		s.restarts <- len(s.pids) - 1
	}
}

// Every kind of temperature stop, in a plain launch and beside Claude Code.
func TestServingAfterAnAMDStop(t *testing.T) {
	sensor := func(c fakeCard) string { return filepath.Join(c.hwmon(), "temp2_input") }
	unreadable := func(s *amdServing) { _ = os.Remove(sensor(s.card)) }
	for name, tc := range map[string]struct {
		trip     func(t *testing.T, s *amdServing) // breaks the serving card
		then     func(t *testing.T, s *amdServing) // once the restart is announced
		limit    time.Duration
		restarts int
		lost     bool
		want     string // in the error of exit status 4; "" keeps serving
		reason   string // what the end after the Claude client names
	}{
		"hot": {trip: func(t *testing.T, s *amdServing) { s.card.set(t, "temp2_input", 111000) },
			want: "junction 111 C >= stop 110 C", reason: "junction 111 C >= stop 110 C"},
		"unreadable, then readable": {trip: func(t *testing.T, s *amdServing) { unreadable(s) },
			then: func(t *testing.T, s *amdServing) { s.card.set(t, "temp2_input", 45000) }, restarts: 1},
		"unreadable, then hot": {trip: func(t *testing.T, s *amdServing) { unreadable(s) },
			then: func(t *testing.T, s *amdServing) { s.card.set(t, "temp2_input", 111000) },
			want: "junction 111 C >= stop 110 C", reason: "junction 111 C >= stop 110 C"},
		"unreadable, then also hot": {trip: func(t *testing.T, s *amdServing) { unreadable(s) },
			then: func(t *testing.T, s *amdServing) { s.card.set(t, "temp3_input", 96000) },
			want: "memory 96 C >= stop 95 C", reason: "memory 96 C >= stop 95 C"},
		"unreadable for good": {trip: func(t *testing.T, s *amdServing) { unreadable(s) }, limit: 500 * time.Millisecond,
			want: wdCardA + " temp2_input unreadable (", reason: wdCardA + " temp2_input unreadable ("},
		"card gone": {trip: func(t *testing.T, s *amdServing) { s.onBus(t, false); unreadable(s) }, lost: true,
			want: "GPU " + wdCardA + " (AMD) is gone from the PCI bus", reason: "temp2_input unreadable"},
		"unreadable, then gone": {trip: func(t *testing.T, s *amdServing) { unreadable(s) },
			then: func(t *testing.T, s *amdServing) { s.onBus(t, false) }, lost: true,
			want: "GPU " + wdCardA + " (AMD) is gone from the PCI bus", reason: "temp2_input unreadable"},
	} {
		for _, besideClaude := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s, beside Claude %v", name, besideClaude), func(t *testing.T) {
				s := newAMDServing(t)
				if tc.limit > 0 {
					s.limit = tc.limit
				}
				if tc.then != nil {
					s.onSay = func(line int) {
						if line == 1 {
							tc.then(t, s)
						}
					}
				}
				type end struct {
					status int
					err    error
				}
				ended := make(chan end, 1)
				run := func(stop <-chan struct{}) {
					status, err := s.serve(stop)
					ended <- end{status, err}
				}
				var stopServing func()
				if besideClaude {
					stopServing = superviseBesideClient(run).stop
				} else {
					stop, done := make(chan struct{}), make(chan struct{})
					go func() { defer close(done); run(stop) }()
					stopServing = func() { close(stop); <-done }
				}
				watchdogPID := func() int {
					launchAMDGuard.mu.Lock()
					defer launchAMDGuard.mu.Unlock()
					return launchAMDGuard.watchdogPID
				}
				firstWatchdog := watchdogPID()
				tc.trip(t, s)
				if tc.want != "" {
					var e end
					select {
					case e = <-ended:
					case <-time.After(60 * time.Second):
						t.Fatal("the loop goes on")
					}
					stopServing()
					var lost *cardLostError
					if e.status != exitNoRestart || e.err == nil || !strings.Contains(e.err.Error(), tc.want) || errors.As(e.err, &lost) != tc.lost {
						t.Fatalf("status %d: %v", e.status, e.err)
					}
					if len(s.pids) != 1 || s.p.IsRunning() {
						t.Fatalf("servers started: %v, running: %v", s.pids, s.p.IsRunning())
					}
					// The Claude client's exit reads the reason again (exitOnAMDStop).
					if why := amdStopReason(); !strings.Contains(why, tc.reason) {
						t.Fatalf("reason %q", why)
					}
					return
				}
				select {
				case <-s.restarts:
				case e := <-ended:
					t.Fatalf("not restarted: %d %v", e.status, e.err)
				case <-time.After(60 * time.Second):
					t.Fatal("not restarted")
				}
				if watchdog := watchdogPID(); watchdog == firstWatchdog || !alive(watchdog) || amdStopReason() != "" {
					t.Fatalf("watchdog %d after %d, stop %q", watchdog, firstWatchdog, amdStopReason())
				}
				if len(s.budget.at) != tc.restarts || !strings.Contains(s.said[0], wdCardA+" temp2_input unreadable") || !strings.Contains(s.said[0], "restart 1 of at most 3 an hour") {
					t.Fatalf("budget %d, said %q", len(s.budget.at), s.said)
				}
				// The new watchdog works: heat ends the second server for good.
				s.card.set(t, "temp2_input", 111000)
				select {
				case e := <-ended:
					if e.status != exitNoRestart || !strings.Contains(e.err.Error(), "junction 111 C >= stop 110 C") || len(s.pids) != 2 {
						t.Fatalf("status %d after %d servers: %v", e.status, len(s.pids), e.err)
					}
				case <-time.After(60 * time.Second):
					t.Fatal("the restarted server is not stopped at 111 C")
				}
				stopServing()
			})
		}
	}
}

// The user's stop, or the Claude client's exit, ends the wait for a sensor.
func TestStopEndsTheWaitForASensor(t *testing.T) {
	s := newAMDServing(t)
	waiting := make(chan struct{})
	s.onSay = func(line int) {
		if line == 1 {
			close(waiting)
		}
	}
	status := -1
	beside := superviseBesideClient(func(stop <-chan struct{}) { status, _ = s.serve(stop) })
	if err := os.Remove(filepath.Join(s.card.hwmon(), "temp2_input")); err != nil {
		t.Fatal(err)
	}
	select {
	case <-waiting:
	case <-time.After(60 * time.Second):
		t.Fatal("no restart announced")
	}
	beside.stop()
	if status != 0 || len(s.pids) != 1 || amdSensorStop() == "" {
		t.Fatalf("status %d, servers %v, stop %q", status, s.pids, amdSensorStop())
	}
}

// A sensor that fails again between the wait and the start costs a restart, not
// the server; nothing runs meanwhile.
func TestRestartRefusedByASensorIsTriedAgain(t *testing.T) {
	noDelays(t)
	starts := 0
	refused := fmt.Errorf("start server: %w", &server.StartRefused{Err: &amdUnreadableError{PCI: wdCardA, Path: "temp2_input", Err: errors.New("no answer")}})
	r := backendRecovery{budget: &restartBudget{}, release: released, say: func(string) {}, start: func() error {
		if starts++; starts < maxServingRestarts {
			return refused
		}
		return nil
	}}
	if err := r.run(make(chan struct{}), "x"); err != nil || starts != maxServingRestarts {
		t.Fatalf("starts=%d err=%v", starts, err)
	}
	starts = -10
	if err := r.run(make(chan struct{}), "x"); err == nil || recoveryExitStatus(err) != exitNoRestart || starts != -10 {
		t.Fatalf("over the budget: starts=%d err=%v", starts, err)
	}
}

// A card-subset plan leaves cards to other programs: the bus watch and the wait
// for free memory take the plan's cards only, the temperature stop all of them.
func TestCardsOutsideACardSubset(t *testing.T) {
	resetStartHooks(t)
	root := t.TempDir()
	caps := &detect.Capabilities{}
	for i, pci := range []string{wdCardA, wdCardB} {
		newFakeCard(t, root, pci, 110)
		busCard(t, root, pci, 10, true)
		caps.GPUs = append(caps.GPUs, detect.GPU{Index: i, Name: "AMD Test Card", PCIBusID: pci, VRAMTotalMB: 32000})
	}
	if err := installAMDGuard(amdRequest(false, wdCardA, wdCardB), nil, nil, amdHostChecks{Root: root, BusyMiB: amdBusyMiB}, t.TempDir()); err != nil {
		t.Fatal(err)
	}
	for name, tc := range map[string]struct {
		strategy *placement.Strategy
		used     []string
		idle     []string
	}{
		"subset":     {&placement.Strategy{Devices: []int{1}, TensorSplit: []float64{0, 1}}, []string{wdCardB}, []string{wdCardA}},
		"subset -ot": {&placement.Strategy{Devices: []int{1}, TensorSplit: []float64{0, 1}, OTString: "x=CPU"}, []string{wdCardB}, []string{wdCardA}},
		"every card": {&placement.Strategy{TensorSplit: []float64{1, 1}}, []string{wdCardA, wdCardB}, nil},
		// Without --device the backend opens a card with no layers as well.
		"split": {&placement.Strategy{TensorSplit: []float64{0, 1}}, []string{wdCardB}, nil},
	} {
		t.Run(name, func(t *testing.T) {
			cards, idle := servingCards(tc.strategy, caps, nil, nil), idleCards(tc.strategy, caps)
			var used []string
			for _, c := range cards {
				used = append(used, c.Address)
			}
			if !slices.Equal(used, tc.used) || !slices.Equal(idle, tc.idle) {
				t.Fatalf("used %v, idle %v", used, idle)
			}
			for _, pci := range []string{wdCardA, wdCardB} {
				watch := servingCardWatch(root, cards, idle, 0)
				busCard(t, root, pci, 10, false)
				watch.lost()
				lost := watch.lost()
				busCard(t, root, pci, 10, true)
				if want := !slices.Contains(tc.idle, pci); (lost != nil) != want || lost != nil && lost.Address != pci {
					t.Errorf("%s left the bus: lost %v", pci, lost)
				}
			}
		})
	}
	if got := amdWatchedCards(); !slices.Equal(got, []string{wdCardA, wdCardB}) {
		t.Fatalf("the temperature stop covers %v", got)
	}
}
