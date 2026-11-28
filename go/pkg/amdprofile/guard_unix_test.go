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
