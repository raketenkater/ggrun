//go:build unix

package amdprofile

import (
	"bufio"
	"encoding/json"
	"io"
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
		// The card's lock is a file lock, invisible to the race detector:
		// the fake card's writes and the reads below share a mutex.
		var wmu sync.Mutex
		sys := h.sysfs()
		inner := sys.Write
		sys.Write = func(p, v string) error { wmu.Lock(); defer wmu.Unlock(); return inner(p, v) }
		nWrites := func() int { wmu.Lock(); defer wmu.Unlock(); return len(c.writes) }
		g := &Guard{sys: sys, opts: GuardOptions{JournalDir: journal, OnLost: func(m string) { lostCh <- m }}, cards: map[string]Card{addrA: held}}
		go g.lostGuardian()
		select { // it has its snapshot and waits for the lock
		case <-waiting:
		case <-time.After(5 * time.Second):
			t.Fatal("lostGuardian did not wait for the card's lock")
		}
		writes := nWrites()
		if dropped {
			g.mu.Lock()
			delete(g.cards, addrA) // what Drop does
			g.mu.Unlock()
		}
		if n := nWrites(); n != writes {
			t.Fatalf("%d writes while the lock was held", n-writes)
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

// Two launches race for one idle card: exactly one sets COMPUTE and the
// other joins it. The card stays on COMPUTE while either holds it and is
// restored when the last one ends, whichever order they end in.
func TestTwoLaunchesOneCard(t *testing.T) {
	for _, setterFirst := range []bool{true, false} {
		h := newFakeHost(t)
		c := h.add(t, addrA, 0, "auto")
		journal := t.TempDir()
		var mu sync.Mutex
		sys := h.sysfs()
		inner := sys.Write
		sys.Write = func(p, v string) error { mu.Lock(); defer mu.Unlock(); return inner(p, v) }
		var wg sync.WaitGroup
		outs := make([]Outcome, 2)
		gs := make([]*Guard, 2)
		for i := range outs {
			g, err := StartGuard(sys, testGuardOptions(t, h.root, journal))
			if err != nil {
				t.Fatal(err)
			}
			gs[i] = g
			defer func() { _ = g.Release(5 * time.Second) }()
			wg.Add(1)
			go func(i int, g *Guard) {
				defer wg.Done()
				outs[i] = sys.Apply([]string{addrA}, g)[0]
			}(i, g)
		}
		wg.Wait()
		if outs[0].Set == outs[1].Set || outs[0].Joined == outs[1].Joined || outs[0].Set == outs[0].Joined ||
			!outs[0].Compute || !outs[1].Compute {
			t.Fatalf("outcomes %+v", outs)
		}
		setter, joiner := gs[0], gs[1]
		if outs[1].Set {
			setter, joiner = gs[1], gs[0]
		}
		if n := len(journalHolders(t, journal)); n != 2 {
			t.Fatalf("holders %d", n)
		}
		first, last := setter, joiner
		if !setterFirst {
			first, last = joiner, setter
		}
		writes, held := len(c.writes), onDisk(t, h.root)
		if c.level != "manual" || c.active != 5 {
			t.Fatalf("card %s/%d", c.level, c.active)
		}
		if err := first.Release(5 * time.Second); err != nil {
			t.Fatal(err)
		}
		if len(c.writes) != writes || onDisk(t, h.root) != held || len(journalHolders(t, journal)) != 1 {
			t.Fatalf("setterFirst=%v: the first to end changed the card: %v %q", setterFirst, c.writes[writes:], onDisk(t, h.root))
		}
		if err := last.Release(5 * time.Second); err != nil {
			t.Fatal(err)
		}
		if got := onDisk(t, h.root); got != restoredOnDisk {
			t.Fatalf("setterFirst=%v: not restored by the last: %q", setterFirst, got)
		}
		if _, err := os.Stat(filepath.Join(journal, addrA+".json")); !os.IsNotExist(err) {
			t.Fatalf("journal kept: %v", err)
		}
	}
}

// onDisk is the card's two files: a guardian writes them directly, so the
// fake card's own state does not see its restore.
func onDisk(t *testing.T, root string) string {
	t.Helper()
	dir := filepath.Join(root, addrA)
	return readTrim(t, filepath.Join(dir, LevelFile)) + "|" + readTrim(t, filepath.Join(dir, ProfileFile))
}

// restoredOnDisk is what a guardian's restore of BOOTUP_DEFAULT at auto writes.
const restoredOnDisk = "auto|0"

func journalHolders(t *testing.T, dir string) []holderEntry {
	t.Helper()
	j, err := readJournal(dir, addrA)
	if err != nil {
		t.Fatalf("journal: %v", err)
	}
	return j.holders()
}

// joinerMain is a launch process that joins the change on addrA (it only
// reads sysfs), says "joined <guardian pid>" and waits to be killed.
func joinerMain() int {
	root, journal := os.Getenv(testRootEnv), os.Getenv(testJoinerEnv)
	exe, _ := os.Executable()
	g, err := StartGuard(Sysfs{Root: root}, GuardOptions{Exe: exe, JournalDir: journal, Env: []string{testRootEnv + "=" + root}})
	if err != nil {
		return 3
	}
	if o := (Sysfs{Root: root}).Apply([]string{addrA}, g)[0]; !o.Joined {
		_, _ = os.Stdout.WriteString("not joined: " + o.Note + "\n")
		return 4
	}
	_, _ = os.Stdout.WriteString("joined " + strconv.Itoa(g.cmd.Process.Pid) + "\n")
	time.Sleep(time.Minute)
	return 0
}

const testJoinerEnv = "AMDPROFILE_TEST_JOINER"

func startJoiner(t *testing.T, root, journal string) (*exec.Cmd, int) {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	j := exec.Command(exe)
	j.Env = append(os.Environ(), testRootEnv+"="+root, testJoinerEnv+"="+journal)
	stdout, _ := j.StdoutPipe()
	if err := j.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = j.Process.Kill(); _ = j.Wait() })
	line, _ := bufio.NewReader(stdout).ReadString('\n')
	gpid, err := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(line, "joined ")))
	if !strings.HasPrefix(line, "joined ") || err != nil {
		t.Fatalf("joiner: %q", line)
	}
	return j, gpid
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for !cond() {
		if time.Now().After(deadline) {
			t.Fatalf("timed out waiting for %s", what)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// Holders in other processes: a joiner killed with SIGKILL is removed by its
// guardian and the card stays; a joiner killed together with its guardian
// leaves a stale entry, which the last live holder prunes before it restores.
func TestJoinedHoldersKilled(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	journal := filepath.Join(t.TempDir(), "amd-profile")
	g, err := StartGuard(h.sysfs(), testGuardOptions(t, h.root, journal))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = g.Release(5 * time.Second) }()
	if out := h.sysfs().Apply([]string{addrA}, g); !out[0].Set {
		t.Fatalf("outcome %+v", out[0])
	}
	if !Joinable(h.sysfs(), journal, addrA) {
		t.Fatal("a held change is not joinable")
	}
	j1, _ := startJoiner(t, h.root, journal)
	j2, g2 := startJoiner(t, h.root, journal)
	if n := len(journalHolders(t, journal)); n != 3 {
		t.Fatalf("holders %d", n)
	}
	writes, held := len(c.writes), onDisk(t, h.root)

	_ = j1.Process.Signal(syscall.SIGKILL) // the launch alone: its guardian leaves
	_ = j1.Wait()
	waitFor(t, "the killed joiner's guardian to leave", func() bool { return len(journalHolders(t, journal)) == 2 })
	if len(c.writes) != writes || onDisk(t, h.root) != held {
		t.Fatalf("a joiner's end changed the card: %v %q", c.writes[writes:], onDisk(t, h.root))
	}

	// Launch and guardian both killed, stopped first so neither can leave.
	_ = syscall.Kill(g2, syscall.SIGSTOP)
	_ = j2.Process.Signal(syscall.SIGSTOP)
	_ = syscall.Kill(g2, syscall.SIGKILL)
	_ = j2.Process.Signal(syscall.SIGKILL)
	_ = j2.Wait()
	waitFor(t, "the killed guardian to be reaped", func() bool { return !processRuns(g2, 0) })
	if n := len(journalHolders(t, journal)); n != 2 || len(c.writes) != writes || onDisk(t, h.root) != held {
		t.Fatalf("holders %d writes %v %q", n, c.writes[writes:], onDisk(t, h.root))
	}

	if err := g.Release(5 * time.Second); err != nil {
		t.Fatal(err)
	}
	if got := onDisk(t, h.root); got != restoredOnDisk {
		t.Fatalf("the last live holder did not restore: %q", got)
	}
	if _, err := os.Stat(filepath.Join(journal, addrA+".json")); !os.IsNotExist(err) {
		t.Fatalf("journal kept: %v", err)
	}
}

// The launch that set COMPUTE ends cleanly while a joiner runs: the card
// stays. Then the joiner is killed with SIGKILL: its own guardian, now the
// last holder, restores the card at once, without waiting for a next launch.
func TestJoinerKilledAfterSetterEndsRestoresAtOnce(t *testing.T) {
	h := newFakeHost(t)
	h.add(t, addrA, 0, "auto")
	journal := filepath.Join(t.TempDir(), "amd-profile")
	g, err := StartGuard(h.sysfs(), testGuardOptions(t, h.root, journal))
	if err != nil {
		t.Fatal(err)
	}
	if out := h.sysfs().Apply([]string{addrA}, g); !out[0].Set {
		t.Fatalf("outcome %+v", out[0])
	}
	held := onDisk(t, h.root)
	j, _ := startJoiner(t, h.root, journal)
	if err := g.Release(5 * time.Second); err != nil {
		t.Fatal(err)
	}
	if got := onDisk(t, h.root); got != held || len(journalHolders(t, journal)) != 1 {
		t.Fatalf("the setter's end changed the card while the joiner runs: %q", got)
	}
	_ = j.Process.Signal(syscall.SIGKILL)
	_ = j.Wait()
	waitFor(t, "the joiner's guardian to restore", func() bool { return onDisk(t, h.root) == restoredOnDisk })
	waitFor(t, "the record to go", func() bool {
		_, err := os.Stat(filepath.Join(journal, addrA+".json"))
		return os.IsNotExist(err)
	})
}

// A guardian dies while its launch holds the card with another launch: the
// launch leaves the record by its own entry (launch pid and guardian pid) and
// does not restore; the other launch's end then restores.
func TestLostGuardianLeavesASharedCard(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 0, "auto")
	journal := t.TempDir()
	lostCh := make(chan string, 1)
	opts := testGuardOptions(t, h.root, journal)
	opts.OnLost = func(m string) { lostCh <- m }
	g1, err := StartGuard(h.sysfs(), opts)
	if err != nil {
		t.Fatal(err)
	}
	g2, err := StartGuard(h.sysfs(), testGuardOptions(t, h.root, journal))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = g2.Release(5 * time.Second) }()
	if o := h.sysfs().Apply([]string{addrA}, g1)[0]; !o.Set {
		t.Fatalf("outcome %+v", o)
	}
	if o := h.sysfs().Apply([]string{addrA}, g2)[0]; !o.Joined {
		t.Fatalf("outcome %+v", o)
	}
	writes, held := len(c.writes), onDisk(t, h.root)
	_ = g1.cmd.Process.Kill()
	var msg string
	select {
	case msg = <-lostCh:
	case <-time.After(5 * time.Second):
		t.Fatal("no OnLost")
	}
	if !strings.Contains(msg, "still held by another ggrun launch") || len(c.writes) != writes || onDisk(t, h.root) != held {
		t.Fatalf("message %q writes %v %q", msg, c.writes[writes:], onDisk(t, h.root))
	}
	if hs := journalHolders(t, journal); len(hs) != 1 || !g2.isSelf(hs[0]) {
		t.Fatalf("holders %+v", hs)
	}
	if err := g2.Release(5 * time.Second); err != nil {
		t.Fatal(err)
	}
	if got := onDisk(t, h.root); got != restoredOnDisk {
		t.Fatalf("not restored by the last holder: %q", got)
	}
}

// F2: a killed process its parent has not reaped yet (a zombie) does not
// run: a holder whose launch and guardian are zombies is dead, and the next
// launch repairs its card. A running child does run.
func TestZombieHolderIsDead(t *testing.T) {
	run := exec.Command("sleep", "30")
	if err := run.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = run.Process.Kill(); _ = run.Wait() }()
	if !processRuns(run.Process.Pid, processStart(run.Process.Pid)) {
		t.Fatal("a running child does not run")
	}
	z := exec.Command("sleep", "30")
	if err := z.Start(); err != nil {
		t.Fatal(err)
	}
	pid := z.Process.Pid
	start := processStart(pid)
	defer func() { _ = z.Wait() }() // reaped only at the end
	_ = z.Process.Signal(syscall.SIGKILL)
	waitFor(t, "the child to become a zombie", func() bool { return processState(pid) == 'Z' })
	if processRuns(pid, 0) || processRuns(pid, start) || (holderEntry{PID: pid, Start: start, Guardian: pid, GuardianStart: start}).live() {
		t.Fatal("a zombie runs")
	}

	h := newFakeHost(t)
	c := h.add(t, addrA, 5, "manual")
	dir := t.TempDir()
	card := Card{Address: addrA, PrevLevel: "auto", PrevProfile: 0, PrevName: "BOOTUP_DEFAULT", Compute: 5, WroteManual: true, PostLevel: "manual", PostProfile: 5}
	writeJournal(t, dir, journalEntry{Card: card, Holders: []holderEntry{{PID: pid, Start: start, Guardian: pid, GuardianStart: start}}, BootID: bootID()})
	if Joinable(h.sysfs(), dir, addrA) {
		t.Fatal("a zombie's change is joinable")
	}
	if lines := Reconcile(h.sysfs(), dir); len(lines) != 1 || c.level != "auto" || c.active != 0 {
		t.Fatalf("a zombie kept the card: %v card %s/%d", lines, c.level, c.active)
	}
}

// F3: another launch is between its writes and Held (the card on COMPUTE,
// its record without a result, its card lock held): Joinable waits for that
// lock and decides on the completed record. A change that does not complete
// within pendingWait is not joinable.
func TestJoinableWaitsForAChangeUnderWay(t *testing.T) {
	start := processStart(os.Getpid())
	if start == 0 {
		t.Skip("no process start times")
	}
	old := pendingWait
	defer func() { pendingWait = old }()
	intent := Card{Address: addrA, PrevLevel: "auto", PrevProfile: 0, PrevName: "BOOTUP_DEFAULT", Compute: 5}
	done := intent
	done.WroteManual, done.PostLevel, done.PostProfile = true, "manual", 5
	self := []holderEntry{{PID: os.Getpid(), Start: start}}

	h := newFakeHost(t)
	h.add(t, addrA, 5, "manual")
	dir := t.TempDir()
	writeJournal(t, dir, journalEntry{Card: intent, Holders: self, BootID: bootID()})
	setter, err := lockCard(dir, addrA)
	if err != nil {
		t.Fatal(err)
	}
	go func(dir string) {
		time.Sleep(300 * time.Millisecond)
		_ = saveJournal(dir, journalEntry{Card: done, Holders: self, BootID: bootID()}) // Held
		setter()
	}(dir)
	t0 := time.Now()
	if !Joinable(h.sysfs(), dir, addrA) || time.Since(t0) < 250*time.Millisecond {
		t.Fatalf("not joined after the change completed (waited %s)", time.Since(t0))
	}

	pendingWait = 200 * time.Millisecond
	dir = t.TempDir()
	writeJournal(t, dir, journalEntry{Card: intent, Holders: self, BootID: bootID()})
	stuck, err := lockCard(dir, addrA)
	if err != nil {
		t.Fatal(err)
	}
	defer stuck()
	t0 = time.Now()
	if Joinable(h.sysfs(), dir, addrA) {
		t.Fatal("an unfinished change is joinable")
	}
	if d := time.Since(t0); d < 150*time.Millisecond || d > 2*time.Second {
		t.Fatalf("waited %s, want about pendingWait", d)
	}
}

// COMPUTE that ggrun did not set (no record) is neither joined nor restored
// by any launch.
func TestForeignComputeUntouchedByTwoLaunches(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 5, "manual")
	journal := t.TempDir()
	held := onDisk(t, h.root)
	if Joinable(h.sysfs(), journal, addrA) {
		t.Fatal("foreign COMPUTE joinable")
	}
	for i := 0; i < 2; i++ {
		g, err := StartGuard(h.sysfs(), testGuardOptions(t, h.root, journal))
		if err != nil {
			t.Fatal(err)
		}
		o := h.sysfs().Apply([]string{addrA}, g)[0]
		if o.Set || o.Joined || !o.Compute || !strings.Contains(o.Note, "not restored by ggrun") {
			t.Fatalf("outcome %+v", o)
		}
		if _, err := os.Stat(filepath.Join(journal, addrA+".json")); !os.IsNotExist(err) {
			t.Fatalf("a record of a foreign change: %v", err)
		}
		if err := g.Release(5 * time.Second); err != nil {
			t.Fatal(err)
		}
	}
	if len(c.writes) != 0 || onDisk(t, h.root) != held {
		t.Fatalf("foreign COMPUTE written: %v %q", c.writes, onDisk(t, h.root))
	}
}

// A record whose only holder is a reused PID (same PID, other start time) has
// no holder: it is not joined; the launch repairs the card and sets it anew.
// The same record with the real start time (written in the single-holder
// format of earlier versions) is joined and becomes a two-holder list.
func TestJoinPIDReuseAndOldFormat(t *testing.T) {
	start := processStart(os.Getpid())
	if start == 0 {
		t.Skip("no process start times")
	}
	card := Card{Address: addrA, PrevLevel: "auto", PrevProfile: 0, PrevName: "BOOTUP_DEFAULT", Compute: 5, WroteManual: true, PostLevel: "manual", PostProfile: 5}

	h := newFakeHost(t)
	c := h.add(t, addrA, 5, "manual")
	journal := t.TempDir()
	writeJournal(t, journal, journalEntry{Card: card, Holders: []holderEntry{{PID: os.Getpid(), Start: start + 1}}, BootID: bootID()})
	if Joinable(h.sysfs(), journal, addrA) {
		t.Fatal("a reused PID counts as a holder")
	}
	g, err := StartGuard(h.sysfs(), testGuardOptions(t, h.root, journal))
	if err != nil {
		t.Fatal(err)
	}
	o := h.sysfs().Apply([]string{addrA}, g)[0]
	if !o.Set || o.Joined || !strings.Contains(o.Note, "previous launch ended") {
		t.Fatalf("outcome %+v", o)
	}
	if hs := journalHolders(t, journal); len(hs) != 1 || !g.isSelf(hs[0]) {
		t.Fatalf("holders %+v", hs)
	}
	if err := g.Release(5 * time.Second); err != nil || onDisk(t, h.root) != restoredOnDisk {
		t.Fatalf("release %v card %q", err, onDisk(t, h.root))
	}

	h = newFakeHost(t)
	c = h.add(t, addrA, 5, "manual")
	journal = t.TempDir()
	held := onDisk(t, h.root)
	writeJournal(t, journal, journalEntry{Card: card, Holder: os.Getpid(), HolderStart: start, BootID: bootID()})
	g, err = StartGuard(h.sysfs(), testGuardOptions(t, h.root, journal))
	if err != nil {
		t.Fatal(err)
	}
	if o := h.sysfs().Apply([]string{addrA}, g)[0]; !o.Joined || o.Card != card || len(c.writes) != 0 {
		t.Fatalf("outcome %+v writes %v", o, c.writes)
	}
	j, err := readJournal(journal, addrA)
	if err != nil || len(j.Holders) != 2 || j.Holder != 0 || j.Guardian != 0 {
		t.Fatalf("journal %+v %v", j, err)
	}
	if err := g.Release(5 * time.Second); err != nil {
		t.Fatal(err)
	}
	if hs := journalHolders(t, journal); len(hs) != 1 || hs[0].PID != os.Getpid() || hs[0].Guardian != 0 || len(c.writes) != 0 || onDisk(t, h.root) != held {
		t.Fatalf("after the joiner left: holders %+v writes %v %q", hs, c.writes, onDisk(t, h.root))
	}
}

// The next launch repairs a multi-holder record only when every holder is
// gone; a record with a live holder is pruned to it and the card left.
func TestReconcileMultiHolderRecord(t *testing.T) {
	start := processStart(os.Getpid())
	if start == 0 {
		t.Skip("no process start times")
	}
	card := Card{Address: addrA, PrevLevel: "auto", PrevProfile: 0, PrevName: "BOOTUP_DEFAULT", Compute: 5, WroteManual: true, PostLevel: "manual", PostProfile: 5}
	dead1 := holderEntry{PID: os.Getpid(), Start: start + 1}
	dead2 := holderEntry{PID: os.Getppid(), Start: processStart(os.Getppid()) + 1, Guardian: os.Getpid(), GuardianStart: start + 2}
	live := holderEntry{PID: os.Getpid(), Start: start}

	h := newFakeHost(t)
	c := h.add(t, addrA, 5, "manual")
	dir := t.TempDir()
	p := writeJournal(t, dir, journalEntry{Card: card, Holders: []holderEntry{dead1, dead2}, BootID: bootID()})
	if lines := Reconcile(h.sysfs(), dir); len(lines) != 1 || c.level != "auto" || c.active != 0 {
		t.Fatalf("stale record: %v card %s/%d", lines, c.level, c.active)
	}
	if _, err := os.Stat(p); !os.IsNotExist(err) {
		t.Fatal("stale record kept")
	}

	h = newFakeHost(t)
	c = h.add(t, addrA, 5, "manual")
	dir = t.TempDir()
	writeJournal(t, dir, journalEntry{Card: card, Holders: []holderEntry{dead1, live, dead2}, BootID: bootID()})
	if lines := Reconcile(h.sysfs(), dir); len(lines) != 0 || len(c.writes) != 0 {
		t.Fatalf("live holder's card reconciled: %v writes %v", lines, c.writes)
	}
	j, err := readJournal(dir, addrA)
	if err != nil || len(j.Holders) != 1 || j.Holders[0] != live {
		t.Fatalf("not pruned to the live holder: %+v %v", j, err)
	}
}

// A guardian whose launch is not in the card's record (another launch set the
// card again after it was changed away) leaves card and record to that
// record's live holders, and reports nothing.
func TestGuardianNotInRecordLeavesIt(t *testing.T) {
	h := newFakeHost(t)
	c := h.add(t, addrA, 5, "manual")
	dir := t.TempDir()
	card := Card{Address: addrA, PrevLevel: "auto", PrevProfile: 0, PrevName: "BOOTUP_DEFAULT", Compute: 5, WroteManual: true, PostLevel: "manual", PostProfile: 5}
	other := holderEntry{PID: os.Getpid(), Start: processStart(os.Getpid())}
	p := writeJournal(t, dir, journalEntry{Card: card, Holders: []holderEntry{other}, BootID: bootID()})
	before, _ := os.ReadFile(p)
	b, _ := json.Marshal(guardMessage{Op: "held", Card: card})
	if code := GuardMain(h.root, []string{dir}, strings.NewReader(string(b)+"\n"), io.Discard); code != 0 {
		t.Fatalf("exit %d report %v", code, ReadReport(dir))
	}
	after, _ := os.ReadFile(p)
	if len(c.writes) != 0 || string(after) != string(before) {
		t.Fatalf("writes %v record %s", c.writes, after)
	}
}
