//go:build linux

package server

import (
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

func setStartHooks(t *testing.T, pre func() error, guard func(*Process) error) {
	t.Helper()
	oldPre, oldGuard := PreStartCheck, StartGuard
	PreStartCheck, StartGuard = pre, guard
	t.Cleanup(func() { PreStartCheck, StartGuard = oldPre, oldGuard })
}

// A refused pre-start check starts nothing.
func TestPreStartCheckRefusesBeforeTheBackendRuns(t *testing.T) {
	marker := filepath.Join(t.TempDir(), "ran")
	script := writeScript(t, "touch "+marker+"\nexec sleep 30\n")
	setStartHooks(t, func() error { return errors.New("card too hot") }, nil)
	_, err := StartWithTimeout([]string{script}, 59985, 5*time.Second)
	var refused *StartRefused
	if !errors.As(err, &refused) || !strings.Contains(err.Error(), "card too hot") {
		t.Fatalf("start: %v", err)
	}
	time.Sleep(200 * time.Millisecond)
	if _, statErr := os.Stat(marker); statErr == nil {
		t.Fatal("the backend ran although the pre-start check refused it")
	}
}

// A guard that cannot arm fails the start and stops the backend it was
// handed, including what that process started (Stop ends the whole tree).
func TestStartGuardFailureStopsTheBackend(t *testing.T) {
	pidFile := filepath.Join(t.TempDir(), "pid")
	script := writeScript(t, "sleep 30 &\necho $! > "+pidFile+"\nexec sleep 30\n")
	var guarded int
	setStartHooks(t, nil, func(p *Process) error {
		guarded = p.Cmd.Process.Pid
		for i := 0; i < 50; i++ {
			if _, err := os.Stat(pidFile); err == nil {
				break
			}
			time.Sleep(20 * time.Millisecond)
		}
		return errors.New("watchdog did not arm")
	})
	_, err := StartWithTimeout([]string{script}, 59984, 5*time.Second)
	var refused *StartRefused
	if !errors.As(err, &refused) || !strings.Contains(err.Error(), "watchdog did not arm") {
		t.Fatalf("start: %v", err)
	}
	data, _ := os.ReadFile(pidFile)
	child, _ := strconv.Atoi(strings.TrimSpace(string(data)))
	for _, pid := range []int{guarded, child} {
		if pid <= 0 {
			t.Fatalf("pid not recorded: guarded %d child %d", guarded, child)
		}
		gone := false
		for i := 0; i < 100 && !gone; i++ {
			gone = syscall.Kill(pid, 0) != nil || zombie(pid)
			time.Sleep(20 * time.Millisecond)
		}
		if !gone {
			_ = syscall.Kill(pid, syscall.SIGKILL)
			t.Fatalf("pid %d still runs after the guard failed", pid)
		}
	}
}

func zombie(pid int) bool {
	data, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/stat")
	if err != nil {
		return true
	}
	s := string(data)
	i := strings.LastIndexByte(s, ')')
	return i >= 0 && strings.HasPrefix(strings.TrimSpace(s[i+1:]), "Z")
}
