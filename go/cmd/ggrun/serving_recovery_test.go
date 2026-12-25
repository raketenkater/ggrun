package main

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/raketenkater/ggrun/pkg/config"
	"github.com/raketenkater/ggrun/pkg/detect"
	"github.com/raketenkater/ggrun/pkg/placement"
	"github.com/raketenkater/ggrun/pkg/server"
)

// slotServer is a backend whose /health always answers and whose /slots body
// the test drives.
type slotServer struct {
	mu     sync.Mutex
	status int
	body   string
	silent bool // /slots never answers
}

func (s *slotServer) set(body string) {
	s.mu.Lock()
	s.status, s.body = http.StatusOK, body
	s.mu.Unlock()
}

func (s *slotServer) start(t *testing.T) string {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/slots" {
			return
		}
		s.mu.Lock()
		status, body, silent := s.status, s.body, s.silent
		s.mu.Unlock()
		if silent {
			<-r.Context().Done()
			return
		}
		w.WriteHeader(status)
		_, _ = w.Write([]byte(body))
	}))
	t.Cleanup(srv.Close)
	return srv.URL
}

func slotBody(processing bool, task, prompt, decoded int) string {
	return fmt.Sprintf(`[{"id":0,"is_processing":%v,"id_task":%d,"n_prompt_tokens_processed":%d,"next_token":[{"has_next_token":true,"n_decoded":%d}]},{"id":1,"is_processing":false}]`,
		processing, task, prompt, decoded)
}

func fastMonitor(baseURL string) *servingMonitor {
	return &servingMonitor{healthURL: baseURL + "/health", slotsURL: baseURL + "/slots",
		interval: 5 * time.Millisecond, probeTimeout: 100 * time.Millisecond,
		hangAfter: 200 * time.Millisecond, silentAfter: 10 * time.Second, note: func(string) {}}
}

// monitorFor runs m against a live backend for at most d.
func monitorFor(m *servingMonitor, b servingBackend, d time.Duration) servingFault {
	ctx, cancel := context.WithTimeout(context.Background(), d)
	defer cancel()
	return m.run(ctx, b)
}

// A request whose counters stand still is a hang although /health answers and
// the process burns CPU: a GPU wait can spin.
func TestMonitorReportsARequestWithoutProgress(t *testing.T) {
	s := &slotServer{}
	s.set(slotBody(true, 7, 4096, 0))
	b := newFakeBackend()
	b.burning = true
	if f := monitorFor(fastMonitor(s.start(t)), b, 5*time.Second); !strings.Contains(f.hang, "no progress") {
		t.Fatalf("fault = %+v, want a hang", f)
	}
}

// Prompt reading and generation each move one counter; either keeps a request
// alive for any length of time.
func TestMonitorKeepsASlowRequestThatMoves(t *testing.T) {
	for name, body := range map[string]func(i int) string{
		"prompt": func(i int) string { return slotBody(true, 7, 100*i, 0) },
		"decode": func(i int) string { return slotBody(true, 7, 4096, i) },
		"task":   func(i int) string { return slotBody(true, i, 0, 0) },
	} {
		t.Run(name, func(t *testing.T) {
			s := &slotServer{}
			s.set(body(1))
			done := make(chan struct{})
			defer close(done)
			go func() {
				for i := 2; ; i++ {
					select {
					case <-done:
						return
					case <-time.After(40 * time.Millisecond):
						s.set(body(i))
					}
				}
			}()
			m := fastMonitor(s.start(t))
			m.hangAfter = 600 * time.Millisecond
			if f := monitorFor(m, newFakeBackend(), 1500*time.Millisecond); f != (servingFault{}) {
				t.Fatalf("a moving request was reported: %+v", f)
			}
		})
	}
}

func TestMonitorKeepsAnIdleServer(t *testing.T) {
	s := &slotServer{}
	s.set(slotBody(false, 7, 4096, 90))
	if f := monitorFor(fastMonitor(s.start(t)), newFakeBackend(), 700*time.Millisecond); f != (servingFault{}) {
		t.Fatalf("an idle server was reported: %+v", f)
	}
}

// A main loop stuck outside a decode answers /health but no longer /slots.
func TestMonitorReportsSlotsThatStopAnswering(t *testing.T) {
	s := &slotServer{}
	s.set(slotBody(false, 7, 4096, 90))
	url := s.start(t)
	time.AfterFunc(50*time.Millisecond, func() { s.mu.Lock(); s.silent = true; s.mu.Unlock() })
	if f := monitorFor(fastMonitor(url), newFakeBackend(), 5*time.Second); !strings.Contains(f.hang, "no progress") {
		t.Fatalf("fault = %+v, want a hang", f)
	}
}

// An engine that never answered /slots is not judged by its silence.
func TestMonitorNeedsOneSlotAnswerFirst(t *testing.T) {
	s := &slotServer{silent: true}
	if f := monitorFor(fastMonitor(s.start(t)), newFakeBackend(), 700*time.Millisecond); f != (servingFault{}) {
		t.Fatalf("fault = %+v", f)
	}
}

// With /health silent as well, the HTTP side is starved: a process that still
// computes is kept.
func TestMonitorKeepsABusyServerWhoseHTTPSideIsSilent(t *testing.T) {
	m := fastMonitor(strings.TrimSuffix(silentHealth(t), "/health"))
	m.probeTimeout, m.silentAfter, m.slotsAnswered = 20*time.Millisecond, 100*time.Millisecond, true
	b := newFakeBackend()
	b.burning = true
	if f := monitorFor(m, b, 700*time.Millisecond); f != (servingFault{}) {
		t.Fatalf("fault = %+v", f)
	}
}

// Some engines answer /slots only between two batches. A batch that takes half
// the hang limit must not look like a hang because polls in between time out.
func TestMonitorWaitsForAnEngineThatAnswersBetweenBatches(t *testing.T) {
	const step = 410 * time.Millisecond
	start := time.Now()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/slots" {
			return
		}
		batch := int(time.Since(start)/step) + 1
		select {
		case <-r.Context().Done():
			return
		case <-time.After(time.Until(start.Add(time.Duration(batch) * step))):
		}
		_, _ = w.Write([]byte(slotBody(true, 7, 8192*batch, 0)))
	}))
	defer srv.Close()
	m := fastMonitor(srv.URL)
	m.interval, m.probeTimeout, m.hangAfter, m.slotsAnswered = 10*time.Millisecond, 5*time.Millisecond, 2*step-time.Millisecond, true
	if f := monitorFor(m, newFakeBackend(), 10*step); f != (servingFault{}) {
		t.Fatalf("a working server was reported: %+v", f)
	}
}

func TestMonitorTakesTheLimitOfTheNewArgv(t *testing.T) {
	m := &servingMonitor{hangAfter: servingHangFloor}
	m.retime(&config.Config{}, []string{"-b", "8192"})
	if m.hangAfter != 819*time.Second {
		t.Fatalf("limit %s", m.hangAfter)
	}
	m.hangAfter = 0
	if m.retime(&config.Config{}, []string{"-b", "8192"}); m.hangAfter != 0 {
		t.Fatal("a rule without counters came back on")
	}
}

// A backend without usable slot counters must never be judged by them, and the
// user is told once.
func TestMonitorTurnsTheHangRuleOffWithoutCounters(t *testing.T) {
	for name, tc := range map[string]struct {
		status int
		body   string
	}{
		"missing":     {http.StatusNotFound, ""},
		"disabled":    {http.StatusNotImplemented, `{"error":{}}`},
		"locked":      {http.StatusUnauthorized, `{"error":{}}`},
		"no counters": {http.StatusOK, `[{"id":0,"state":1,"id_task":3,"next_token":{"n_decoded":0}}]`},
		"no prompt":   {http.StatusOK, `[{"id":0,"is_processing":true,"id_task":3,"next_token":{"n_decoded":0}}]`},
	} {
		t.Run(name, func(t *testing.T) {
			s := &slotServer{status: tc.status, body: tc.body}
			var notes []string
			m := newServingMonitor(&config.Config{}, s.start(t), nil, nil, func(n string) { notes = append(notes, n) })
			if m.hangAfter != 0 || m.silentAfter != servingSilentAfter {
				t.Fatalf("limits %s / %s, want the hang rule off and the silence rule on", m.hangAfter, m.silentAfter)
			}
			m.interval = 5 * time.Millisecond
			if f := monitorFor(m, newFakeBackend(), 100*time.Millisecond); f != (servingFault{}) {
				t.Fatalf("fault without counters: %+v", f)
			}
			if len(notes) != 1 {
				t.Fatalf("notes = %q, want exactly one", notes)
			}
		})
	}
}

func TestMonitorStaysOnAndSilentForAUsableBackend(t *testing.T) {
	s := &slotServer{}
	s.set(slotBody(false, 1, 10, 5))
	m := newServingMonitor(&config.Config{}, s.start(t), []string{"-b", "2048"}, nil, func(n string) { t.Errorf("unexpected note %q", n) })
	if m.hangAfter != 10*time.Minute {
		t.Fatalf("hang limit %s", m.hangAfter)
	}
}

// Asking a server that may sleep for its slots would keep it awake.
func TestMonitorLeavesASleepingServerAlone(t *testing.T) {
	var asked atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) { asked.Add(1) }))
	defer srv.Close()
	m := newServingMonitor(&config.Config{}, srv.URL, []string{"--sleep-idle-seconds", "60"}, nil, func(string) {})
	if m.hangAfter != 0 || asked.Load() != 0 {
		t.Fatalf("limit %s after %d requests", m.hangAfter, asked.Load())
	}
}

func TestMonitorReportsASilentIdleProcess(t *testing.T) {
	url := strings.TrimSuffix(silentHealth(t), "/health")
	m := fastMonitor(url)
	m.probeTimeout, m.hangAfter, m.silentAfter = 20*time.Millisecond, 10*time.Second, 150*time.Millisecond
	if f := monitorFor(m, newFakeBackend(), 5*time.Second); !strings.Contains(f.hang, "used no CPU") {
		t.Fatalf("fault = %+v, want a hang", f)
	}
	busy := newFakeBackend()
	busy.burning = true
	if f := monitorFor(m, busy, 500*time.Millisecond); f != (servingFault{}) {
		t.Fatalf("a process that uses CPU was reported: %+v", f)
	}
}

func TestServingHangLimits(t *testing.T) {
	for _, tc := range []struct {
		setting       string
		args          []string
		hang, silence time.Duration
	}{
		{"", nil, 10 * time.Minute, 3 * time.Minute},
		{"auto", []string{"-b", "2048"}, 10 * time.Minute, 3 * time.Minute},
		{"auto", []string{"--batch-size", "8192"}, 819 * time.Second, 3 * time.Minute},
		{"1200", []string{"-b", "8192"}, 20 * time.Minute, 3 * time.Minute},
		{"0", []string{"-b", "8192"}, 0, 0},
	} {
		hang, silence := servingHangLimits(&config.Config{ServeHangTimeout: tc.setting}, tc.args)
		if hang != tc.hang || silence != tc.silence {
			t.Errorf("%q %v: %s / %s, want %s / %s", tc.setting, tc.args, hang, silence, tc.hang, tc.silence)
		}
	}
}

// The watch stops a hung backend and hands the reason on.
func TestServingWatchStopsAHungBackend(t *testing.T) {
	b := newFakeBackend()
	w := fastServingWatch
	w.monitor = func(context.Context) servingFault { return servingFault{hang: "hung"} }
	var got servingFault
	stopped := false
	w.onFault = func(f servingFault) { got = f }
	w.onStop = func() { stopped = true }
	if !waitForShutdownCrashOrWedge(b, make(chan struct{}), answeringHealth(t), w) {
		t.Fatal("a hang must end the watch as a crash")
	}
	if got.hang != "hung" || !stopped || b.IsRunning() {
		t.Fatalf("fault=%+v stopped=%v running=%v", got, stopped, b.IsRunning())
	}
}

func TestBackendExitClasses(t *testing.T) {
	for name, tc := range map[string]struct {
		code      int
		onPurpose bool
	}{
		"clean exit": {0, true}, "SIGINT": {130, true}, "SIGTERM": {143, true}, "Windows Ctrl+C": {0xC000013A, true},
		"SIGSEGV": {139, false}, "SIGABRT": {134, false}, "SIGKILL": {137, false}, "SIGBUS": {135, false},
		"status 1": {1, false}, "status 2": {2, false},
	} {
		if got := backendStoppedOnPurpose(tc.code); got != tc.onPurpose {
			t.Errorf("%s: stopped on purpose = %v, want %v", name, got, tc.onPurpose)
		}
	}
}

func TestRestartBudgetIsRolling(t *testing.T) {
	b := &restartBudget{}
	start := time.Now()
	for i, want := range []time.Duration{0, 30 * time.Second, 5 * time.Minute} {
		number, delay, ok := b.take(start.Add(time.Duration(i) * 10 * time.Minute))
		if !ok || number != i+1 || delay != want {
			t.Fatalf("restart %d: number=%d delay=%s ok=%v, want delay %s", i+1, number, delay, ok, want)
		}
	}
	if _, _, ok := b.take(start.Add(59 * time.Minute)); ok {
		t.Fatal("a fourth restart within the hour was allowed")
	}
	if number, delay, ok := b.take(start.Add(61 * time.Minute)); !ok || number != 3 || delay != 5*time.Minute {
		t.Fatalf("after the first one aged out: number=%d delay=%s ok=%v", number, delay, ok)
	}
}

func noDelays(t *testing.T) {
	old := servingRestartDelays
	servingRestartDelays = [maxServingRestarts]time.Duration{}
	t.Cleanup(func() { servingRestartDelays = old })
}

func released(<-chan struct{}) error { return nil }

func TestRecoveryRetriesAFailedLoadThenGivesUp(t *testing.T) {
	noDelays(t)
	starts, said := 0, []string{}
	r := backendRecovery{budget: &restartBudget{}, release: released, say: func(s string) { said = append(said, s) },
		start: func() error { starts++; return &server.StartupFailure{Err: errors.New("exited during startup")} }}
	err := r.run(make(chan struct{}), "the server died")
	if starts != maxServingRestarts || err == nil || !strings.Contains(err.Error(), "gives up") || recoveryExitStatus(err) != exitNoRestart {
		t.Fatalf("starts=%d err=%v", starts, err)
	}
	if len(said) != maxServingRestarts || !strings.Contains(said[0], "the server died. Restarting it with the same command (restart 1 of at most 3 an hour)") {
		t.Fatalf("said %q", said)
	}
	// The budget is spent for the next death as well.
	if err := r.run(make(chan struct{}), "the server died"); err == nil || starts != maxServingRestarts {
		t.Fatalf("restarted over the budget: starts=%d err=%v", starts, err)
	}
}

// RESTARTS_PER_HOUR sets the number; each restart after the third waits as long
// as the third.
func TestRestartsPerHourIsAnOption(t *testing.T) {
	for _, c := range []struct{ set, want int }{{0, 0}, {1, 1}, {5, 5}} {
		cfg := config.Defaults()
		if err := cfg.SetOption("RESTARTS_PER_HOUR", strconv.Itoa(c.set), "file"); err != nil {
			t.Fatal(err)
		}
		b, now := &restartBudget{config: cfg}, time.Now()
		for i := range c.want {
			if _, delay, ok := b.take(now); !ok || i >= 2 && delay != 5*time.Minute {
				t.Errorf("%d an hour, restart %d: allowed %v, delay %s", c.set, i+1, ok, delay)
			}
		}
		if _, _, ok := b.take(now); ok {
			t.Errorf("%d an hour: one more was allowed", c.set)
		}
	}

	noDelays(t)
	cfg := config.Defaults()
	if err := cfg.SetOption("RESTARTS_PER_HOUR", "0", "file"); err != nil {
		t.Fatal(err)
	}
	r := backendRecovery{budget: &restartBudget{config: cfg}, release: released, say: func(s string) { t.Errorf("said %q", s) },
		start: func() error { t.Error("restarted"); return nil }}
	if err := r.run(make(chan struct{}), "the server died"); err == nil || !strings.Contains(err.Error(), "RESTARTS_PER_HOUR=0") || recoveryExitStatus(err) != exitNoRestart {
		t.Errorf("no restarts: %v", err)
	}
}

func setPreStartCheck(t *testing.T, check func() error) {
	old := server.PreStartCheck
	server.PreStartCheck = check
	t.Cleanup(func() { server.PreStartCheck = old })
}

// A watchdog that stopped a hot card's backend must not be answered with a
// restart, by ggrun or by a service manager.
func TestSafetyCheckEndsARecovery(t *testing.T) {
	noDelays(t)
	tripped := false
	setPreStartCheck(t, func() error {
		if tripped {
			return errors.New("card too hot")
		}
		return nil
	})
	starts, said := 0, 0
	r := backendRecovery{budget: &restartBudget{}, release: released, say: func(string) { said++ }, start: func() error {
		starts++
		tripped = true // the watchdog ends this load
		return &server.StartupFailure{Err: errors.New("exited during startup")}
	}}
	for i := 0; i < 2; i++ { // the second run finds the trip before any start
		err := r.run(make(chan struct{}), "x")
		if err == nil || !strings.Contains(err.Error(), "card too hot") || recoveryExitStatus(err) != exitNoRestart || starts != 1 || said != 1 {
			t.Fatalf("run %d: err=%v starts=%d said=%d", i, err, starts, said)
		}
	}
	refusedStart := fmt.Errorf("start server: %w", &server.StartRefused{Err: errors.New("watchdog did not arm")})
	if recoveryExitStatus(refusedStart) != exitNoRestart {
		t.Fatal("a refused start must not be tried again by a service manager")
	}
}

func TestStartBlockedNamesTheLostCardFirst(t *testing.T) {
	root := t.TempDir()
	busCard(t, root, cardA, 10, true)
	busCard(t, root, cardB, 10, true)
	w := fakeRelease(root)
	wait := func() error { return w.run(make(chan struct{})) }
	if err := startBlocked(w.watch, wait, startRefusal); err != nil {
		t.Fatalf("nothing is wrong: %v", err)
	}
	setPreStartCheck(t, func() error { return errors.New("sensors unreadable") })
	if err := startBlocked(w.watch, wait, startRefusal); err == nil || !strings.Contains(err.Error(), "sensors unreadable") || recoveryExitStatus(err) != exitNoRestart {
		t.Fatalf("refusal: %v", err)
	}
	busCard(t, root, cardB, 10, false)
	var lost *cardLostError
	if err := startBlocked(w.watch, wait, startRefusal); !errors.As(err, &lost) || lost.card.Address != cardB {
		t.Fatalf("lost card: %v", err)
	}
}

// The release check is what keeps a second backend from starting beside the old
// one: it runs before every start, and again when a delay lies between.
func TestRecoveryChecksTheReleaseBeforeEveryStart(t *testing.T) {
	alive := &backendAliveError{"still there"}
	for name, tc := range map[string]struct {
		delay  time.Duration
		failAt int // which release call fails, 0 for none
		want   string
	}{
		"no delay":                       {0, 0, "release start"},
		"no delay, old backend alive":    {0, 1, "release"},
		"delay":                          {time.Millisecond, 0, "release release start"},
		"delay, old backend alive":       {time.Millisecond, 1, "release"},
		"delay, refused after the delay": {time.Millisecond, 2, "release release"},
	} {
		t.Run(name, func(t *testing.T) {
			noDelays(t)
			servingRestartDelays[0] = tc.delay
			var calls []string
			releases := 0
			r := backendRecovery{budget: &restartBudget{}, say: func(string) {},
				release: func(<-chan struct{}) error {
					calls = append(calls, "release")
					if releases++; releases == tc.failAt {
						return alive
					}
					return nil
				},
				start: func() error { calls = append(calls, "start"); return nil }}
			err := r.run(make(chan struct{}), "x")
			if got := strings.Join(calls, " "); got != tc.want {
				t.Errorf("calls %q, want %q", got, tc.want)
			}
			if (tc.failAt == 0) != (err == nil) || (err != nil && !errors.Is(err, alive)) {
				t.Errorf("err = %v", err)
			}
		})
	}
}

// A start that failed before any process ran fails again next time.
func TestRecoveryEndsOnARefusedStart(t *testing.T) {
	noDelays(t)
	starts := 0
	r := backendRecovery{budget: &restartBudget{}, release: released, say: func(string) {},
		start: func() error { starts++; return errors.New("refusing to start") }}
	if err := r.run(make(chan struct{}), "x"); err == nil || starts != 1 {
		t.Fatalf("starts=%d err=%v", starts, err)
	}
}

func TestStopCancelsARecovery(t *testing.T) {
	never := func() error { t.Error("started a backend after the stop"); return nil }
	t.Run("before", func(t *testing.T) {
		stop := make(chan struct{})
		close(stop)
		r := backendRecovery{budget: &restartBudget{}, release: released, start: never, say: func(string) {}}
		if err := r.run(stop, "x"); !errors.Is(err, errServingStopped) {
			t.Fatal(err)
		}
	})
	t.Run("during the delay", func(t *testing.T) {
		stop := make(chan struct{})
		r := backendRecovery{budget: &restartBudget{at: []time.Time{time.Now()}}, release: released, start: never, say: func(string) {}}
		time.AfterFunc(50*time.Millisecond, func() { close(stop) })
		begin := time.Now()
		if err := r.run(stop, "x"); !errors.Is(err, errServingStopped) || time.Since(begin) > 5*time.Second {
			t.Fatalf("err=%v after %s", err, time.Since(begin))
		}
	})
	t.Run("during the load", func(t *testing.T) {
		stop := make(chan struct{})
		r := backendRecovery{budget: &restartBudget{}, release: released, say: func(string) {}, start: func() error {
			close(stop)
			return &server.StartupFailure{Err: server.ErrStartCanceled}
		}}
		if err := r.run(stop, "x"); !errors.Is(err, errServingStopped) {
			t.Fatal(err)
		}
	})
}

// Claude Code mode: the loop restarts the backend while the client runs, and
// the client's exit cancels a restart in progress instead of racing it.
func TestLoopBesideClientRestartsAndStopsWithIt(t *testing.T) {
	noDelays(t)
	b := newFakeBackend()
	var starts atomic.Int32
	loading := make(chan struct{})
	beside := superviseBesideClient(func(stop <-chan struct{}) {
		r := backendRecovery{budget: &restartBudget{}, release: released, say: func(string) {}, start: func() error {
			if starts.Add(1) == 1 {
				b = newFakeBackend()
				time.AfterFunc(30*time.Millisecond, func() { _ = b.Stop() })
				return nil
			}
			close(loading)
			<-stop // a second load, cut short by the client's exit
			return &server.StartupFailure{Err: server.ErrStartCanceled}
		}}
		for waitForShutdownCrashOrWedge(b, stop, "http://127.0.0.1:0/health", fastServingWatch) {
			if r.run(stop, "died") != nil {
				return
			}
		}
	})
	_ = b.Stop()
	select {
	case <-loading:
	case <-time.After(5 * time.Second):
		t.Fatal("the backend was not restarted twice beside the client")
	}
	done := make(chan struct{})
	go func() { beside.stop(); beside.stop(); close(done) }()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("the client's exit did not end the loop")
	}
	if n := starts.Load(); n != 2 {
		t.Fatalf("%d starts", n)
	}
}

// busCard writes one card into a fake sysfs root. present=false leaves the
// directory but answers configuration reads with all ones, like a card that
// dropped off the bus.
func busCard(t *testing.T, root, address string, usedMB int, present bool) {
	t.Helper()
	dir := filepath.Join(root, "sys/bus/pci/devices", address)
	if err := os.MkdirAll(dir, 0o755); err != nil {
		t.Fatal(err)
	}
	id := []byte{0x02, 0x10, 0xa1, 0x66}
	if !present {
		id = []byte{0xff, 0xff, 0xff, 0xff}
	}
	for name, data := range map[string][]byte{"config": id, "mem_info_vram_used": []byte(fmt.Sprintf("%d\n", usedMB<<20))} {
		if err := os.WriteFile(filepath.Join(dir, name), data, 0o644); err != nil {
			t.Fatal(err)
		}
	}
}

// later runs f after d; the test does not end before f has.
func later(t *testing.T, d time.Duration, f func()) {
	done := make(chan struct{})
	time.AfterFunc(d, func() { defer close(done); f() })
	t.Cleanup(func() { <-done })
}

const (
	cardA = "0000:01:00.0"
	cardB = "0000:02:00.0"
)

func fakeRelease(root string) releaseWait {
	cards := []servingCard{{Name: "A", Address: cardA, Index: 0, BaselineMB: 10, TotalMB: 32000, MemoryFile: true},
		{Name: "B", Address: cardB, Index: 1, BaselineMB: 10, TotalMB: 32000, MemoryFile: true}}
	return releaseWait{cards: cards, watch: newCardWatch(root, cards, 50*time.Millisecond),
		usedMB: func(c servingCard) (int, bool) { return cardMemoryFileMB(root, c.Address) },
		gone:   func() bool { return true }, poll: 5 * time.Millisecond, limit: 300 * time.Millisecond, flatFor: 60 * time.Millisecond, say: func(string) {}}
}

// Without a reading from the time it served, only the use before the launch says
// that the memory is back.
func TestReleaseWaitsForEveryCard(t *testing.T) {
	root := t.TempDir()
	busCard(t, root, cardA, 12, true)
	busCard(t, root, cardB, 30000, true)
	w := fakeRelease(root)
	err := w.run(make(chan struct{}))
	if err == nil || !strings.Contains(err.Error(), cardB+" (B) still holds 30000 MiB, 10 MiB before the launch") || recoveryExitStatus(err) != exitNoRestart {
		t.Fatalf("held memory: %v", err)
	}
	w.limit = 20 * time.Second
	later(t, 50*time.Millisecond, func() { busCard(t, root, cardB, 10+failedLaunchGPUReleaseToleranceMB, true) })
	if err := w.run(make(chan struct{})); err != nil {
		t.Fatalf("memory came back: %v", err)
	}
}

// servedRelease is fakeRelease after a server that held 20000 MiB on each card.
func servedRelease(t *testing.T, root string) releaseWait {
	busCard(t, root, cardA, 20010, true)
	busCard(t, root, cardB, 20010, true)
	w := fakeRelease(root)
	measureHeld(w.cards, w.usedMB)
	if c := w.cards[1]; !c.Measured || c.HeldMB != 20000 {
		t.Fatalf("card = %+v", c)
	}
	busCard(t, root, cardA, 10, true)
	return w
}

// Another program that grew on a card does not keep the server down while the
// same server still fits.
func TestReleaseAcceptsAnotherProgramWithRoomLeft(t *testing.T) {
	root := t.TempDir()
	w := servedRelease(t, root)
	busCard(t, root, cardB, 10+200, true)
	w.limit = 20 * time.Second
	begin := time.Now()
	if err := w.run(make(chan struct{})); err != nil {
		t.Fatal(err)
	}
	if time.Since(begin) < w.flatFor {
		t.Fatal("accepted before the reading was steady")
	}
}

func TestReleaseNamesACardWithoutRoom(t *testing.T) {
	root := t.TempDir()
	w := servedRelease(t, root)
	busCard(t, root, cardB, 15000, true)
	err := w.run(make(chan struct{}))
	if err == nil || recoveryExitStatus(err) != exitNoRestart {
		t.Fatalf("err = %v", err)
	}
	for _, want := range []string{cardB, "17000 MiB free", "needs 20064 MiB", "another program or memory that was not released"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("%q does not say %q", err, want)
		}
	}
	// The limit is exact: what it held plus the tolerance.
	limit := w.limit
	w.limit = 20 * time.Second
	busCard(t, root, cardB, 32000-20064, true)
	if err := w.run(make(chan struct{})); err != nil {
		t.Fatalf("exactly enough: %v", err)
	}
	w.limit = limit
	busCard(t, root, cardB, 32000-20063, true)
	if err := w.run(make(chan struct{})); err == nil {
		t.Fatal("1 MiB too little was accepted")
	}
}

// Memory that is still coming back is waited for although enough is free.
func TestReleaseWaitsWhileACardIsStillReleasing(t *testing.T) {
	root := t.TempDir()
	w := servedRelease(t, root)
	busCard(t, root, cardB, 11000, true)
	w.limit = 20 * time.Second
	begin, used := time.Now(), 11000
	var fallingUntil time.Time
	read := w.usedMB
	w.usedMB = func(c servingCard) (int, bool) {
		if c.Address != cardB {
			return read(c)
		}
		if used > 1000 {
			used -= 100 // every poll finds less in use
			fallingUntil = time.Now()
		}
		return used, true
	}
	if err := w.run(make(chan struct{})); err != nil {
		t.Fatal(err)
	}
	if used != 1000 || time.Since(fallingUntil) < w.flatFor {
		t.Fatalf("went on after %s at %d MiB", time.Since(begin), used)
	}
}

// NVIDIA cards take the same rule through their own reading; a reading that
// fails is not an empty card, unless this machine never gave one.
func TestReleaseReadsACardWithoutMemoryFile(t *testing.T) {
	used, ok := 20010, true
	w := releaseWait{cards: []servingCard{{Name: "N", BaselineMB: 10, TotalMB: 24000}}, usedMB: func(servingCard) (int, bool) { return used, ok },
		gone: func() bool { return true }, poll: 5 * time.Millisecond, limit: 20 * time.Second, flatFor: 30 * time.Millisecond, say: func(string) {}}
	measureHeld(w.cards, w.usedMB)
	used = 210
	if err := w.run(make(chan struct{})); err != nil {
		t.Fatalf("room left: %v", err)
	}
	used, ok, w.limit = 0, false, 200*time.Millisecond
	if err := w.run(make(chan struct{})); err == nil || !strings.Contains(err.Error(), "cannot be read") {
		t.Fatalf("a failed reading passed: %v", err)
	}
	w.cards[0].Measured = false
	if err := w.run(make(chan struct{})); err != nil {
		t.Fatalf("a card without any reading blocks the restart: %v", err)
	}
}

func TestReleaseRefusesBesideALivingBackend(t *testing.T) {
	root := t.TempDir()
	busCard(t, root, cardA, 10, true)
	busCard(t, root, cardB, 10, true)
	w := fakeRelease(root)
	w.gone = func() bool { return false }
	err := w.run(make(chan struct{}))
	var alive *backendAliveError
	if !errors.As(err, &alive) || recoveryExitStatus(err) != exitNoRestart {
		t.Fatalf("err = %v", err)
	}
	stop := make(chan struct{})
	close(stop)
	if err := w.run(stop); !errors.Is(err, errServingStopped) {
		t.Fatalf("a stop must end the wait: %v", err)
	}
}

// A card that turns hot while the old backend goes away ends the wait at once,
// also when the check would pass a moment later.
func TestReleaseEndsOnARefusedStartCheck(t *testing.T) {
	root := t.TempDir()
	busCard(t, root, cardA, 10, true)
	busCard(t, root, cardB, 10, true)
	w := fakeRelease(root)
	checks := 0
	w.startCheck = func() error {
		if checks++; checks == 1 {
			return errors.New("junction 111 C >= stop 110 C")
		}
		return nil
	}
	err := w.run(make(chan struct{}))
	var refused *server.StartRefused
	if !errors.As(err, &refused) || checks != 1 || recoveryExitStatus(err) != exitNoRestart {
		t.Fatalf("after %d checks: %v", checks, err)
	}
}

func TestReleaseWaitsForHostMemory(t *testing.T) {
	root := t.TempDir()
	busCard(t, root, cardA, 10, true)
	busCard(t, root, cardB, 10, true)
	w := fakeRelease(root)
	w.hostReady = func() bool { return false }
	if err := w.run(make(chan struct{})); err == nil || !strings.Contains(err.Error(), "host memory") {
		t.Fatalf("err = %v", err)
	}
}

// Another program may hold memory it did not hold at launch; the plan then has
// to fit into what is free, and only after the reading has settled.
func TestHostMemoryBack(t *testing.T) {
	free, fits := 50000, true
	ready := hostMemoryBack(100000, func() int { return free }, func() bool { return fits }, 30*time.Millisecond)
	if ready() {
		t.Fatal("ready while memory may still be returning")
	}
	time.Sleep(40 * time.Millisecond)
	free = 60000 // still rising
	if ready() {
		t.Fatal("ready while memory is rising")
	}
	time.Sleep(40 * time.Millisecond)
	if !ready() {
		t.Fatal("a settled reading that fits the plan was refused")
	}
	fits = false
	if ready() {
		t.Fatal("ready although the plan does not fit")
	}
	free = 99500
	if !ready() {
		t.Fatal("memory back at the baseline was refused")
	}
}

func TestLostCardIsNamedAndNotRestarted(t *testing.T) {
	for name, lose := range map[string]func(t *testing.T, root string){
		"address gone": func(t *testing.T, root string) {
			if err := os.RemoveAll(filepath.Join(root, "sys/bus/pci/devices", cardB)); err != nil {
				t.Fatal(err)
			}
		},
		"reads all ones": func(t *testing.T, root string) { busCard(t, root, cardB, 10, false) },
	} {
		t.Run(name, func(t *testing.T) {
			root := t.TempDir()
			busCard(t, root, cardA, 10, true)
			busCard(t, root, cardB, 10, true)
			w := fakeRelease(root)
			m := fastMonitor("http://127.0.0.1:0")
			m.cards = newCardWatch(root, w.cards, 50*time.Millisecond)
			lose(t, root)
			err := w.run(make(chan struct{}))
			var lost *cardLostError
			if !errors.As(err, &lost) || lost.card.Address != cardB || !strings.Contains(err.Error(), cardB) || recoveryExitStatus(err) != exitNoRestart {
				t.Fatalf("restart check: %v", err)
			}
			f := monitorFor(m, newFakeBackend(), 5*time.Second)
			if f.lost == nil || f.lost.Address != cardB {
				t.Fatalf("while serving: %+v", f)
			}
		})
	}
}

// A driver reset can make a card unreadable for a moment.
func TestCardThatComesBackIsNotLost(t *testing.T) {
	root := t.TempDir()
	busCard(t, root, cardA, 10, true)
	busCard(t, root, cardB, 10, true)
	w := fakeRelease(root)
	w.watch.lostAfter, w.limit = 10*time.Second, 20*time.Second
	busCard(t, root, cardB, 10, false)
	later(t, 20*time.Millisecond, func() { busCard(t, root, cardB, 10, true) })
	if err := w.run(make(chan struct{})); err != nil {
		t.Fatal(err)
	}
}

// A GPU the kernel never listed under its driver's address cannot get lost.
func TestCardWatchIgnoresCardsItNeverSaw(t *testing.T) {
	w := newCardWatch(t.TempDir(), []servingCard{{Name: "A", Address: cardA}, {Name: "B"}}, 0)
	for i := 0; i < 3; i++ {
		if c := w.lost(); c != nil || w.away() {
			t.Fatalf("lost %v", c)
		}
	}
}

func TestServingCardsAreTheCardsOfThePlan(t *testing.T) {
	caps := &detect.Capabilities{GPUs: []detect.GPU{{Index: 0, Name: "A", PCIBusID: "00000000:01:00.0", VRAMTotalMB: 23000, VRAMHeldBackMB: 1000, VRAMReservedMB: 400}, {Index: 1, Name: "B", PCIBusID: "00000000:02:00.0"}}}
	baseline := &detect.Capabilities{GPUs: []detect.GPU{{Index: 3, VRAMUsedMB: 300}, {Index: 5, VRAMUsedMB: 500}}}
	physical := map[int]int{0: 3, 1: 5}
	got := servingCards(&placement.Strategy{Type: placement.MoEOffload}, caps, physical, baseline)
	if len(got) != 2 || got[0].Address != cardA || got[1].Index != 5 || got[1].BaselineMB != 500 || got[0].TotalMB != 23600 {
		t.Fatalf("cards = %+v", got)
	}
	if got := servingCards(&placement.Strategy{TensorSplit: []float64{0, 1}}, caps, physical, baseline); len(got) != 1 || got[0].Address != cardB {
		t.Fatalf("a card the split leaves out is watched: %+v", got)
	}
	if got := servingCards(&placement.Strategy{Type: placement.CPUOnly}, caps, physical, baseline); len(got) != 0 {
		t.Fatalf("a CPU plan watches %+v", got)
	}
}

// A server on several AMD cards that dies is restarted with its own command. One
// that dies out of memory is planned again, by the planner that made its plan.
func TestServingOnAMDCardsRecovers(t *testing.T) {
	noDelays(t)
	for _, subset := range []bool{true, false} {
		for _, c := range []struct {
			name  string
			lines []string
			sized bool
		}{
			{"sized allocation", []string{"ggml_backend_cuda_buffer_type_alloc_buffer: allocating 1500.00 MiB on device 4: cudaMalloc failed: out of memory"}, true},
			{"abort", []string{"ROCm error: out of memory", "  current device: 4, in function ggml_cuda_op_mul_mat at ggml-cuda.cu:2200", "ggml-cuda.cu:114: ROCm error"}, false},
		} {
			t.Run(fmt.Sprintf("%s, card subset %v", c.name, subset), func(t *testing.T) {
				l := newSubsetLaunch(t, "", "0", "False", c.lines...)
				if !subset {
					l.req.cardSubset = nil
				}
				strategy, args := l.plan(t)
				recovery := newLaunchMemoryRecovery()
				p, strategy, args, err := startLaunchWithCUDAOOMRecoveryState(l.req, l.cfg, l.model, strategy, l.be, l.caps, args, 30*time.Second, recovery)
				defer func() { _ = p.Stop() }()
				if err != nil || usesCardSubset(strategy) != subset || slices.Contains(args, "--device") != subset {
					t.Fatalf("devices %v, %v: %q", strategy.Devices, err, args)
				}
				ended := func() (code int, logData string) {
					t.Helper()
					if !waitForShutdownCrashOrWedge(processWatch{p}, make(chan struct{}), backendBaseURL(l.req)+"/health", fastServingWatch) {
						t.Fatal("the end was not seen")
					}
					code, _ = awaitExitCode(p)
					return code, p.LogBuf.String()
				}

				if server, err := os.FindProcess(serverProcessPID(p)); err != nil || server.Kill() != nil {
					t.Fatal("no server to kill")
				}
				if _, logData := ended(); unrecognizedCrashMessage(logData) == "" {
					t.Fatal("no cause")
				} else if _, _, _, _, oom := runtimeLogCUDAOOM(logData, l.caps, l.model, nil, nil); oom {
					t.Fatal("a killed server counts as out of memory")
				}
				r := backendRecovery{budget: &restartBudget{}, release: func(<-chan struct{}) error { return p.Stop() }, say: func(string) {}, start: func() error {
					p, err = startServingAgain(l.req, l.cfg, l.model, l.be, l.caps, args)
					return err
				}}
				if err := r.run(make(chan struct{}), "killed"); err != nil {
					t.Fatal(err)
				}
				if loads := loadedArgvs(t, l.loads); len(loads) != 2 || loads[0] != loads[1] {
					t.Fatalf("restarted with another command: %q", loads)
				}

				if resp, err := http.Get(backendBaseURL(l.req) + "/crash"); err == nil {
					resp.Body.Close()
				}
				code, logData := ended()
				device, allocMB, estimated, _, oom := runtimeLogCUDAOOM(logData, l.caps, l.model, nil, nil)
				if !oom || device != 4 || allocMB <= 0 || estimated == c.sized || backendStoppedOnPurpose(code) {
					t.Fatalf("exit %d, out of memory %v on card %d, %d MiB, estimated %v", code, oom, device, allocMB, estimated)
				}
				_ = p.Stop()
				tag := scopedProbeBackendTagForStrategy(l.req, l.model, l.be, strategy)
				record := func(prior map[int]int) error {
					return recordAbortGrowth(l.cfg.CacheDir, l.model, strategy, tag, l.caps.GPUs, device, allocMB, estimated, prior)
				}
				if err := record(nil); err != nil {
					t.Fatal(err)
				}
				next, nextArgs, err := escalateSizelessRuntimeOOM(estimated, func() (*placement.Strategy, []string, error) {
					return replanServingOOM(l.req, l.cfg, l.model, l.be, l.caps, strategy, args, device, allocMB, recovery)
				}, func() error {
					prior := placement.RuntimeGraphGrowthByGPU(l.cfg.CacheDir, l.model, strategy.ContextSize, strategy.UBatchSize, strategy.KVQuality, strategy.KVPlacement, tag, l.caps.GPUs, strategy.Parallel)
					allocMB = sizelessCUDAOOMReserveMB(l.caps, l.model, device, prior)
					return record(prior)
				})
				if !subset {
					// All experts are on the cards, and the general planner has no
					// other split for that: the launch ends (TestServingOOMReplan).
					if !errors.Is(err, errRuntimeOOMReplanIdentical) {
						t.Fatal(err)
					}
					return
				}
				if err != nil {
					t.Fatal(err)
				}
				if refused := l.req.cardSubset.refused; len(refused) != 1 || refused[0].ShortMB[4] <= 0 {
					t.Fatalf("the card-subset planner did not learn of the failure: %+v", refused)
				}
				if !usesCardSubset(next) || formatCommand(nextArgs) == formatCommand(args) ||
					next.TensorSplit[4] >= strategy.TensorSplit[4] && next.ContextSize >= strategy.ContextSize {
					t.Fatalf("after %v %v at %d: %v %v at %d", strategy.Devices, strategy.TensorSplit, strategy.ContextSize, next.Devices, next.TensorSplit, next.ContextSize)
				}
				var served []string
				if p, _, served, err = startLaunchWithCUDAOOMRecoveryState(l.req, l.cfg, l.model, next, l.be, l.caps, nextArgs, 30*time.Second, recovery); err != nil {
					t.Fatal(err)
				}
				if loads := loadedArgvs(t, l.loads); len(loads) != 3 || !slices.Contains(served, "--device") {
					t.Fatalf("loads %q", loads)
				}
			})
		}
	}
}

// The general planner answers with fewer experts on the card that ran out.
func TestServingOOMReplan(t *testing.T) {
	l := newSubsetLaunch(t, "", "0", "False")
	l.req.cardSubset = nil
	for i := range l.caps.GPUs {
		l.caps.GPUs[i].VRAMTotalMB = amdPlanCardMB / 2
	}
	strategy, args := l.plan(t)
	tag := scopedProbeBackendTagForStrategy(l.req, l.model, l.be, strategy)
	if err := recordAbortGrowth(l.cfg.CacheDir, l.model, strategy, tag, l.caps.GPUs, 4, 1500, false, nil); err != nil {
		t.Fatal(err)
	}
	next, nextArgs, err := replanServingOOM(l.req, l.cfg, l.model, l.be, l.caps, strategy, args, 4, 1500, newLaunchMemoryRecovery())
	if err != nil {
		t.Fatal(err)
	}
	if usesCardSubset(next) || slices.Contains(nextArgs, "--device") || next.TensorSplit[4] >= strategy.TensorSplit[4] {
		t.Fatalf("after %v: devices %v, split %v", strategy.TensorSplit, next.Devices, next.TensorSplit)
	}
}
