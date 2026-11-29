//go:build unix

package amdprofile

import (
	"bufio"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"
)

func testGuardOptions(t *testing.T, root, journal string) GuardOptions {
	t.Helper()
	exe := "/proc/self/exe" // as in production on Linux
	if _, err := os.Stat(exe); err != nil {
		if exe, err = os.Executable(); err != nil {
			t.Fatal(err)
		}
	}
	return GuardOptions{Exe: exe, Argv0: "ggrun", JournalDir: journal, Env: []string{testRootEnv + "=" + root}}
}

func readTrim(t *testing.T, path string) string {
	t.Helper()
	b, _ := os.ReadFile(path)
	return strings.TrimSpace(string(b))
}

// A real guardian: ready handshake, a change announced and held, restore on
// Release (as before exec), journal gone. A child started after the
// guardian (here sleep) does not inherit the pipe, or Release would hang.
func TestGuardRestoresOnRelease(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	journal := filepath.Join(t.TempDir(), "amd-profile")
	g, err := StartGuard(h.sysfs(), testGuardOptions(t, h.root, journal))
	if err != nil {
		t.Fatal(err)
	}
	if g.cmd.SysProcAttr == nil || !g.cmd.SysProcAttr.Setsid || g.cmd.Dir != "/" || g.cmd.Stderr != nil || g.cmd.Args[0] != "ggrun" {
		t.Fatalf("guardian attributes: %+v dir %q", g.cmd.SysProcAttr, g.cmd.Dir)
	}
	if b, err := os.ReadFile("/proc/" + strconv.Itoa(g.cmd.Process.Pid) + "/cmdline"); err == nil && !strings.HasPrefix(string(b), "ggrun\x00"+GuardCommand+"\x00") {
		t.Fatalf("ps shows %q", b)
	}
	out := h.sysfs().Apply([]string{addrA}, g)
	if !out[0].Set || c.level != "manual" {
		t.Fatalf("outcome %+v", out[0])
	}
	if _, err := os.Stat(filepath.Join(journal, addrA+".json")); err != nil {
		t.Fatalf("no journal: %v", err)
	}
	sleeper := exec.Command("sleep", "30")
	if err := sleeper.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = sleeper.Process.Kill(); _ = sleeper.Wait() }()
	if err := g.Release(5 * time.Second); err != nil {
		t.Fatalf("release: %v", err)
	}
	dir := filepath.Join(h.root, addrA)
	if readTrim(t, filepath.Join(dir, LevelFile)) != "auto" || readTrim(t, filepath.Join(dir, ProfileFile)) != "0" {
		t.Fatalf("not restored: %q %q", readTrim(t, filepath.Join(dir, LevelFile)), readTrim(t, filepath.Join(dir, ProfileFile)))
	}
	if _, err := os.Stat(filepath.Join(journal, addrA+".json")); !os.IsNotExist(err) {
		t.Fatalf("journal kept: %v", err)
	}
}

// The guardian dies while the launch runs: the launch restores at once.
func TestGuardLostRestoresAtOnce(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	var mu sync.Mutex
	var lost string
	opts := testGuardOptions(t, h.root, t.TempDir())
	done := make(chan struct{})
	opts.OnLost = func(msg string) { mu.Lock(); lost = msg; mu.Unlock(); close(done) }
	g, err := StartGuard(h.sysfs(), opts)
	if err != nil {
		t.Fatal(err)
	}
	if out := h.sysfs().Apply([]string{addrA}, g); !out[0].Set {
		t.Fatalf("outcome %+v", out[0])
	}
	_ = g.cmd.Process.Kill()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("no OnLost")
	}
	mu.Lock()
	defer mu.Unlock()
	if !strings.Contains(lost, "exited early") || c.level != "auto" || c.active != 0 {
		t.Fatalf("lost %q card %s/%d", lost, c.level, c.active)
	}
}

const testHolderEnv = "AMDPROFILE_TEST_HOLDER"

// holderMain is a launch process for TestGuardRestoresAfterHolderSIGKILL: it
// starts a guardian, announces a change, makes it (manual + COMPUTE, as the
// fake kernel would show it), says "ready" and waits to be killed.
func holderMain() int {
	root, journal := os.Getenv(testRootEnv), os.Getenv(testHolderEnv)
	exe, _ := os.Executable()
	g, err := StartGuard(Sysfs{Root: root}, GuardOptions{Exe: exe, JournalDir: journal, Env: []string{testRootEnv + "=" + root}})
	if err != nil {
		return 3
	}
	card := Card{Address: addrA, PrevLevel: "auto", PrevProfile: 0, PrevName: "BOOTUP_DEFAULT", Compute: 5}
	if err := g.Intent(card); err != nil {
		return 4
	}
	dir := filepath.Join(root, addrA)
	_ = os.WriteFile(filepath.Join(dir, LevelFile), []byte("manual\n"), 0o644)
	_ = os.WriteFile(filepath.Join(dir, ProfileFile), []byte(" 0 BOOTUP_DEFAULT :\n 5        COMPUTE*:\n"), 0o644)
	_, _ = os.Stdout.WriteString("ready\n")
	time.Sleep(time.Minute)
	return 0
}

// The launch process is killed with SIGKILL mid-change: the guardian
// restores from the announced change.
func TestGuardRestoresAfterHolderSIGKILL(t *testing.T) {
	h := newFakeHost(t)
	h.add(t, addrA, 0, "auto")
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	journal := filepath.Join(t.TempDir(), "amd-profile")
	holder := exec.Command(exe)
	holder.Env = append(os.Environ(), testRootEnv+"="+h.root, testHolderEnv+"="+journal)
	stdout, _ := holder.StdoutPipe()
	if err := holder.Start(); err != nil {
		t.Fatal(err)
	}
	line, _ := bufio.NewReader(stdout).ReadString('\n')
	if line != "ready\n" {
		_ = holder.Process.Kill()
		_ = holder.Wait()
		t.Fatalf("holder: %q", line)
	}
	_ = holder.Process.Signal(syscall.SIGKILL)
	_ = holder.Wait()
	dir := filepath.Join(h.root, addrA)
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if readTrim(t, filepath.Join(dir, LevelFile)) == "auto" {
			if p := readTrim(t, filepath.Join(dir, ProfileFile)); p != "0" {
				t.Fatalf("profile %q", p)
			}
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("not restored after SIGKILL: level %q", readTrim(t, filepath.Join(dir, LevelFile)))
}

// A journal whose guardian still runs is not reclaimed by another launch.
func TestReconcileLeavesALiveGuardian(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	journal := t.TempDir()
	g, err := StartGuard(h.sysfs(), testGuardOptions(t, h.root, journal))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = g.Release(5 * time.Second) }()
	if out := h.sysfs().Apply([]string{addrA}, g); !out[0].Set {
		t.Fatal(out[0])
	}
	n := len(c.writes)
	if lines := Reconcile(h.sysfs(), journal); len(lines) != 0 || len(c.writes) != n {
		t.Fatalf("reconciled a live guardian's card: %v", lines)
	}
}

// R5-6: the card lock excludes a second holder until the first releases it.
func TestLockCardExcludes(t *testing.T) {
	dir := t.TempDir()
	unlock, err := lockCard(dir, addrA)
	if err != nil {
		t.Fatal(err)
	}
	got := make(chan struct{})
	go func() {
		u, err := lockCard(dir, addrA)
		if err == nil {
			u()
		}
		close(got)
	}()
	select {
	case <-got:
		t.Fatal("second lock taken while the first is held")
	case <-time.After(100 * time.Millisecond):
	}
	unlock()
	select {
	case <-got:
	case <-time.After(5 * time.Second):
		t.Fatal("second lock never taken")
	}
	if _, err := lockCard(dir, "../x"); err == nil {
		t.Fatal("bad address locked")
	}
}

// R6-2: a lock held by a hung holder is given up after lockWait, and the
// card is left as is with a note.
func TestLockWaitIsBounded(t *testing.T) {
	old := lockWait
	lockWait = 200 * time.Millisecond
	defer func() { lockWait = old }()
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	journal := t.TempDir()
	unlock, err := lockCard(journal, addrA)
	if err != nil {
		t.Fatal(err)
	}
	defer unlock()
	g, err := StartGuard(h.sysfs(), testGuardOptions(t, h.root, journal))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = g.Release(5 * time.Second) }()
	start := time.Now()
	out := h.sysfs().Apply([]string{addrA}, g)
	if out[0].Set || len(c.writes) != 0 || !strings.Contains(out[0].Note, "held the card's lock") || time.Since(start) > 3*time.Second {
		t.Fatalf("outcome %+v writes %v after %s", out[0], c.writes, time.Since(start))
	}
	if lines := Reconcile(h.sysfs(), journal); len(lines) != 0 {
		t.Fatalf("no journal, yet %v", lines)
	}
}

// R6-3: the guardian exits between intent and held: the card is put back,
// and neither a late lostGuardian restore nor the next launch sees a record.
func TestGuardianGoneLeavesNoRecord(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	journal := t.TempDir()
	lostCh := make(chan string, 1)
	opts := testGuardOptions(t, h.root, journal)
	opts.OnLost = func(m string) { lostCh <- m }
	g, err := StartGuard(h.sysfs(), opts)
	if err != nil {
		t.Fatal(err)
	}
	sys := h.sysfs()
	inner := sys.Write
	killed := false
	sys.Write = func(p, v string) error {
		if !killed { // the guardian dies after the intent, before the writes
			killed = true
			_ = g.cmd.Process.Kill()
			<-g.exited
		}
		return inner(p, v)
	}
	out := sys.Apply([]string{addrA}, g)
	if out[0].Set || c.level != "auto" || c.active != 0 || !strings.Contains(out[0].Note, "exited during the change") {
		t.Fatalf("outcome %+v card %s/%d", out[0], c.level, c.active)
	}
	writes := len(c.writes)
	select {
	case m := <-lostCh:
		if m != "the restore guardian exited early; the previous state was put back" {
			t.Fatalf("lost message %q", m)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("no OnLost")
	}
	if len(c.writes) != writes {
		t.Fatalf("a write after Apply: %v", c.writes[writes:])
	}
	if _, err := os.Stat(filepath.Join(journal, addrA+".json")); !os.IsNotExist(err) {
		t.Fatalf("journal kept: %v", err)
	}
}

// notifyWriter signals once per Write.
type notifyWriter struct{ ch chan string }

func (w notifyWriter) Write(b []byte) (int, error) {
	select {
	case w.ch <- string(b):
	default:
	}
	return len(b), nil
}

// lostGuardian takes the card's lock and restores only a card that is still
// held: one the launch put back and dropped while the lock was taken is left
// alone, so a later launch's change is never undone.
func TestLostGuardianLocksAndChecksStill(t *testing.T) {
	oldAfter, oldOut := lockNoticeAfter, lockNoticeOut
	waiting := make(chan string, 1)
	lockNoticeAfter, lockNoticeOut = time.Millisecond, notifyWriter{waiting}
	defer func() { lockNoticeAfter, lockNoticeOut = oldAfter, oldOut }()
	for _, dropped := range []bool{true, false} {
		h := newFakeHost(t)
		c := h.add(t, addrA, 0, "auto")
		held := h.sysfs().Apply([]string{addrA}, &recHolder{})[0].Card
		if c.level != "manual" || c.active != 5 {
			t.Fatalf("setup: card %s/%d", c.level, c.active)
		}
		journal := t.TempDir()
		unlock, err := lockCard(journal, addrA) // an apply holds the card
		if err != nil {
			t.Fatal(err)
		}
		lostCh := make(chan string, 1)
		g := &Guard{sys: h.sysfs(), opts: GuardOptions{JournalDir: journal, OnLost: func(m string) { lostCh <- m }}, cards: map[string]Card{addrA: held}}
		go g.lostGuardian()
		select { // it has its snapshot and waits for the lock
		case <-waiting:
		case <-time.After(5 * time.Second):
			t.Fatal("lostGuardian did not wait for the card's lock")
		}
		writes := len(c.writes)
		if dropped {
			g.mu.Lock()
			delete(g.cards, addrA) // what Drop does
			g.mu.Unlock()
		}
		if len(c.writes) != writes {
			t.Fatalf("a write while the lock was held: %v", c.writes[writes:])
		}
		unlock()
		var msg string
		select {
		case msg = <-lostCh:
		case <-time.After(5 * time.Second):
			t.Fatal("no OnLost")
		}
		if msg != "the restore guardian exited early; the previous state was put back" {
			t.Fatalf("dropped=%v message %q", dropped, msg)
		}
		if dropped && (len(c.writes) != writes || c.level != "manual" || c.active != 5) {
			t.Fatalf("a dropped card was written: %v card %s/%d", c.writes[writes:], c.level, c.active)
		}
		if !dropped && (c.level != "auto" || c.active != 0) {
			t.Fatalf("a held card not restored: %s/%d", c.level, c.active)
		}
	}
}

// A launch that waits for a card's lock longer than lockNoticeAfter says so
// once, and still gives up at lockWait.
func TestLockWaitPrintsOneLine(t *testing.T) {
	oldWait, oldAfter, oldOut := lockWait, lockNoticeAfter, lockNoticeOut
	var buf strings.Builder
	lockWait, lockNoticeAfter, lockNoticeOut = 400*time.Millisecond, 100*time.Millisecond, &buf
	defer func() { lockWait, lockNoticeAfter, lockNoticeOut = oldWait, oldAfter, oldOut }()
	dir := t.TempDir()
	unlock, err := lockCard(dir, addrA)
	if err != nil {
		t.Fatal(err)
	}
	if buf.Len() != 0 {
		t.Fatalf("a free lock printed %q", buf.String())
	}
	if _, err := lockCard(dir, addrA); err == nil || !strings.Contains(err.Error(), "held the card's lock") {
		t.Fatalf("bound not hit: %v", err)
	}
	want := "[launch] AMD power profile: waiting for another ggrun launch to finish changing the power profile of " + addrA + "\n"
	if buf.String() != want {
		t.Fatalf("printed %q, want %q", buf.String(), want)
	}
	unlock()
	if ReleaseWait() <= lockWait {
		t.Fatalf("ReleaseWait %s not above lockWait %s", ReleaseWait(), lockWait)
	}
}

// Two launches race for one idle card: exactly one sets COMPUTE and journals
// it; the other finds it already active and leaves it.
func TestTwoLaunchesOneCard(t *testing.T) {
	h := newFakeHost(t)
	h.add(t, addrA, 0, "auto")
	journal := t.TempDir()
	var mu sync.Mutex
	sys := h.sysfs()
	inner := sys.Write
	sys.Write = func(p, v string) error { mu.Lock(); defer mu.Unlock(); return inner(p, v) }
	var wg sync.WaitGroup
	outs := make([]Outcome, 2)
	for i := range outs {
		g, err := StartGuard(sys, testGuardOptions(t, h.root, journal))
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = g.Release(5 * time.Second) }()
		wg.Add(1)
		go func(i int, g *Guard) {
			defer wg.Done()
			outs[i] = sys.Apply([]string{addrA}, g)[0]
		}(i, g)
	}
	wg.Wait()
	if outs[0].Set == outs[1].Set || !outs[0].Compute || !outs[1].Compute {
		t.Fatalf("outcomes %+v", outs)
	}
}
